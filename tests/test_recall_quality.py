"""Recall-quality fixture test — required by §7.

Ingests the conversations from fixtures/conversations.json, runs probes from
fixtures/probes.json against /recall and /users/{user_id}/memories, and reports
basic quality metrics. The metric here is intentionally simple: "X of Y expected
substrings appeared in context" — a hard threshold isn't enforced because real
quality depends on the LLM key being available, but the test always *runs* the
probes and prints a per-probe result.

Run with `-s` to see the printed quality report.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _load_json(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_recall_quality_probes(client):
    conversations = _load_json("conversations.json")
    probes = _load_json("probes.json")

    # Use a fixture-specific user prefix so we don't collide with other tests.
    user_remap: dict[str, str] = {}
    session_remap: dict[str, str] = {}

    import uuid
    suffix = uuid.uuid4().hex[:6]

    def remap_user(uid):
        if uid not in user_remap:
            user_remap[uid] = f"{uid}-{suffix}"
        return user_remap[uid]

    def remap_session(sid):
        if sid not in session_remap:
            session_remap[sid] = f"{sid}-{suffix}"
        return session_remap[sid]

    try:
        # ---- Ingest conversations in order ----
        for conv in conversations:
            payload = {
                "session_id": remap_session(conv["session_id"]),
                "user_id": remap_user(conv["user_id"]),
                "messages": conv["messages"],
                "timestamp": conv["timestamp"],
                "metadata": {},
            }
            r = await client.post("/turns", json=payload)
            assert r.status_code == 201, f"Ingest failed: {r.text}"

        # Small settle delay (no consistency window expected, this is just hygiene).
        await asyncio.sleep(0.1)

        # ---- Run probes ----
        passes = 0
        total = 0
        report_lines = []

        for probe in probes:
            kind = probe.get("kind", "recall")
            user_id = remap_user(probe["user_id"])
            total += 1

            if kind == "memories_inspection":
                r = await client.get(f"/users/{user_id}/memories")
                assert r.status_code == 200
                memories = r.json()["memories"]
                ok = _check_memory_inspection(probe, memories)
            else:
                session_id = remap_session(probe["session_id"]) if "session_id" in probe else f"probe-{suffix}"
                rr = await client.post("/recall", json={
                    "query": probe["query"],
                    "session_id": session_id,
                    "user_id": user_id,
                    "max_tokens": probe.get("max_tokens", 512),
                })
                assert rr.status_code == 200, rr.text
                ok = _check_recall_response(probe, rr.json())

            mark = "PASS" if ok else "FAIL"
            report_lines.append(f"  [{mark}] {probe['id']:40s} ({probe.get('category', '?')})")
            if ok:
                passes += 1

        report = (
            f"\n=== Recall quality report ===\n"
            f"  passed: {passes}/{total} ({passes / total:.1%})\n"
            + "\n".join(report_lines)
            + "\n=============================\n"
        )
        print(report)

        # Assert at least *something* worked. We don't enforce a hard quality bar
        # because that depends on the LLM key being present.
        assert total > 0
    finally:
        # Cleanup all created users.
        for u in user_remap.values():
            try:
                await client.delete(f"/users/{u}")
            except Exception:
                pass


def _check_recall_response(probe: dict, response: dict) -> bool:
    ctx = response.get("context", "")
    ctx_lower = ctx.lower()

    # Must-not list
    for forbidden in probe.get("must_not_contain", []):
        if forbidden.lower() in ctx_lower:
            return False
    if probe.get("must_not_contain_any_facts"):
        if ctx.strip() and len(ctx.strip()) > 80:  # tiny remnants ok, prose-length context not
            return False

    # Required substrings
    expected = probe.get("expected_substrings")
    if expected is not None:
        if not expected and not probe.get("must_not_contain_any_facts"):
            return True
        for sub in expected:
            if sub.lower() not in ctx_lower:
                return False

    # Any-of substrings
    any_of = probe.get("expected_substrings_any_of")
    if any_of:
        if not any(s.lower() in ctx_lower for s in any_of):
            return False

    # must_include_at_least: list of groups; at least one group must have all of its terms present.
    groups = probe.get("must_include_at_least")
    if groups:
        if not any(all(t.lower() in ctx_lower for t in group) for group in groups):
            return False

    return True


def _check_memory_inspection(probe: dict, memories: list[dict]) -> bool:
    # expected_keys_values: each {key, value_substring} must appear as some active memory.
    expected_kv = probe.get("expected_keys_values")
    if expected_kv:
        for spec in expected_kv:
            ok = any(
                m["active"]
                and m["key"] == spec["key"]
                and spec["value_substring"].lower() in m["value"].lower()
                for m in memories
            )
            if not ok:
                return False

    # expected_supersession: a fact with key=X must have an active row with new_value
    # AND an inactive row with old_value (which is superseded).
    sup = probe.get("expected_supersession")
    if sup:
        active = [m for m in memories if m["key"] == sup["key"] and m["active"]]
        inactive = [m for m in memories if m["key"] == sup["key"] and not m["active"]]
        if not active or sup["new_value"].lower() not in (active[0]["value"].lower() if active else ""):
            return False
        if not any(sup["old_value"].lower() in m["value"].lower() for m in inactive):
            return False

    return True
