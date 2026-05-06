"""Regression eval: re-runs the recall-quality fixture with progressively fewer features enabled.

Used to populate CHANGELOG metrics. Each version corresponds to a feature-flag combination:

  v1: only enable_extraction=False (everything else off)            -- naive turn-as-memory
  v2: enable_extraction=True, rest off                              -- LLM extraction
  v3: + enable_typed_graph                                          -- entity/relation layer
  v4: + enable_associative_edges                                    -- co-occurrence
  v5: + enable_episodes                                             -- episodes + reinforcement
  v6: + enable_hybrid_retrieval                                     -- BM25 + dense + RRF + reranker
  v7: + enable_priority_assembly                                    -- token-budget priority

This script does NOT run the service in different configurations automatically (that
would require docker compose orchestration). Instead, you set the feature flags via
environment variables, restart the service, and re-run. The output of each run is
appended to fixtures/eval_results.jsonl which the CHANGELOG references.

Usage:
    # Set flags in .env, restart service, then:
    python tests/eval_versions.py --version v3 --label "typed graph"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

FIXTURES = Path(__file__).parent.parent / "fixtures"
RESULTS = FIXTURES / "eval_results.jsonl"


async def run(version: str, label: str, base_url: str) -> dict:
    conversations = json.loads((FIXTURES / "conversations.json").read_text())
    probes = json.loads((FIXTURES / "probes.json").read_text())

    import uuid
    suffix = f"{version}-{uuid.uuid4().hex[:6]}"
    user_remap: dict[str, str] = {}
    session_remap: dict[str, str] = {}

    def remap_user(uid):
        user_remap.setdefault(uid, f"{uid}-{suffix}")
        return user_remap[uid]

    def remap_session(sid):
        session_remap.setdefault(sid, f"{sid}-{suffix}")
        return session_remap[sid]

    auth_token = os.environ.get("MEMORY_AUTH_TOKEN", "")
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}

    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=120.0) as client:
        # Ingest
        for conv in conversations:
            await client.post("/turns", json={
                "session_id": remap_session(conv["session_id"]),
                "user_id": remap_user(conv["user_id"]),
                "messages": conv["messages"],
                "timestamp": conv["timestamp"],
                "metadata": {},
            })

        per_category: dict[str, list[bool]] = {}
        per_probe: list[dict] = []

        for probe in probes:
            cat = probe.get("category", "uncategorized")
            uid = remap_user(probe["user_id"])

            if probe.get("kind") == "memories_inspection":
                r = await client.get(f"/users/{uid}/memories")
                memories = r.json().get("memories", [])
                ok = _check_memory_inspection(probe, memories)
            else:
                sid = remap_session(probe["session_id"]) if "session_id" in probe else f"probe-{suffix}"
                r = await client.post("/recall", json={
                    "query": probe["query"],
                    "session_id": sid,
                    "user_id": uid,
                    "max_tokens": probe.get("max_tokens", 512),
                })
                ok = _check_recall_response(probe, r.json())

            per_category.setdefault(cat, []).append(ok)
            per_probe.append({"id": probe["id"], "category": cat, "passed": ok})

        # Cleanup
        for u in user_remap.values():
            try:
                await client.delete(f"/users/{u}")
            except Exception:
                pass

    total = sum(len(v) for v in per_category.values())
    passed = sum(sum(v) for v in per_category.values())
    summary = {
        "version": version,
        "label": label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in per_category.items()},
        "probes": per_probe,
    }
    return summary


def _check_recall_response(probe, response):
    ctx = response.get("context", "")
    cl = ctx.lower()
    for f in probe.get("must_not_contain", []):
        if f.lower() in cl:
            return False
    if probe.get("must_not_contain_any_facts"):
        if ctx.strip() and len(ctx.strip()) > 80:
            return False
    expected = probe.get("expected_substrings")
    if expected is not None:
        if not expected and not probe.get("must_not_contain_any_facts"):
            return True
        for s in expected:
            if s.lower() not in cl:
                return False
    any_of = probe.get("expected_substrings_any_of")
    if any_of and not any(s.lower() in cl for s in any_of):
        return False
    groups = probe.get("must_include_at_least")
    if groups and not any(all(t.lower() in cl for t in g) for g in groups):
        return False
    return True


def _check_memory_inspection(probe, memories):
    for spec in probe.get("expected_keys_values", []):
        if not any(
            m["active"] and m["key"] == spec["key"]
            and spec["value_substring"].lower() in m["value"].lower()
            for m in memories
        ):
            return False
    sup = probe.get("expected_supersession")
    if sup:
        active = [m for m in memories if m["key"] == sup["key"] and m["active"]]
        inactive = [m for m in memories if m["key"] == sup["key"] and not m["active"]]
        if not active or sup["new_value"].lower() not in (active[0]["value"].lower() if active else ""):
            return False
        if not any(sup["old_value"].lower() in m["value"].lower() for m in inactive):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="e.g. v1, v2, ...")
    parser.add_argument("--label", default="", help="human-readable label")
    parser.add_argument("--url", default=os.environ.get("MEMORY_SERVICE_URL", "http://localhost:8080"))
    args = parser.parse_args()

    summary = asyncio.run(run(args.version, args.label or args.version, args.url))
    print(json.dumps(summary, indent=2))

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
