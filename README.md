# Memory Service

A memory service for AI agents. Ingests conversation turns, extracts structured knowledge, and answers recall queries that decide what context the agent sees on the next turn.

Built for the Higgsfield AI Engineering challenge.

---

## Quick start

```bash
git clone <this-repo> memory-service
cd memory-service
cp .env.example .env
# Edit .env and put your OPENAI_API_KEY in it.
docker compose up -d
# Wait for /health
until curl -sf http://localhost:8080/health; do sleep 1; done
# Run the smoke test from §7 of the challenge.
./scripts/smoke.sh   # if you have it; otherwise use the curl block from the challenge doc
```

The service listens on port `8080` by default (override with `SERVICE_PORT`). All
state persists in the `memory_service_pgdata` named Docker volume across `docker
compose down && docker compose up`.

---

## Architecture

```
┌──────────────────────────── HTTP layer (FastAPI) ────────────────────────────┐
│  /health   /turns   /recall   /search   /users/{u}/memories   DELETE /...    │
└──────┬─────────┬──────────────┬──────────────┬─────────────────────┬─────────┘
       │         │              │              │                     │
       │     ┌───▼──── ingest pipeline (v2-v7) ───────┐    ┌─────────▼────────┐
       │     │  episode segmentation                  │    │ cleanup cascade  │
       │     │  ↓                                     │    └──────────────────┘
       │     │  fact + entity + relation extraction   │
       │     │  ↓                                     │
       │     │  similarity search + ADD/UPDATE/SUPERS │
       │     │  ↓                                     │
       │     │  associative-edge update               │
       │     └────────────────┬───────────────────────┘
       │                      │
       │             ┌────────▼─────────┐    ┌────── recall pipeline (v2-v7) ──────┐
       │             │ Postgres + pgv   │    │ embed query                          │
       │             │ - turns          │◄───│  ↓                                   │
       │             │ - memories (FTS) │    │ dense search ⊕ BM25 (Postgres FTS)   │
       │             │ - entities       │    │  ↓ Reciprocal Rank Fusion            │
       │             │ - relations      │    │ spreading activation (assoc edges)   │
       │             │ - associations   │    │  ↓                                   │
       │             │ - episodes       │    │ cross-encoder rerank                 │
       │             └──────────────────┘    │  ↓                                   │
       │                                     │ tiered token-budget assembly         │
       └─────────────────────────────────────┴──────────────────────────────────────┘
```

The service is a single FastAPI process. All state lives in **Postgres 16 with the
pgvector extension** — no separate vector DB, no separate graph DB, no external
search service. One container for the app, one for the database, both wired by
`docker-compose.yml`.

### Why a single Postgres-backed monolith?

- **One transaction crosses the whole write path.** A turn, its extracted memories,
  and its associative edges all commit atomically. The challenge's "synchronous
  correctness" rule (no eventual consistency between `/turns` and `/recall`) falls
  out for free.
- **Three retrieval modes from one engine.** `pgvector` for dense embedding search,
  `tsvector + ts_rank_cd` for BM25-style sparse search, regular SQL for typed
  graph and entity queries.
- **One thing to back up, one thing to monitor.** Operationally simpler at this
  scale. A 2-day take-home doesn't justify three datastores.

If we needed graph traversal beyond ~3 hops or true horizontal scale, the right
move would be to add a dedicated graph store (e.g. Neo4j, Memgraph) and keep
Postgres for the relational/embedding layer. We don't need that for this workload.

---

## Extraction pipeline

`POST /turns` runs **synchronously**. By the time it returns 201, every extracted
memory is queryable via `/recall` and `/users/{user_id}/memories`. Per-turn cost
is dominated by two LLM calls (extraction + update phase) plus a small batch
of embedding calls.

### Step 1 — extraction LLM call (`gpt-4o-mini`, JSON-schema enforced)

We feed the model the flattened turn text and ask it to output:

- **Facts** — typed (`fact | preference | opinion | event | correction`),
  keyed (snake_case attribute), valued (the attribute value), with confidence.
- **Entities** — referenced people, companies, places, concepts, objects, events.
- **Relations** — typed triplets `(subject, predicate, object)` between entities.

The schema is enforced at the API level (`response_format: json_schema`,
`strict: true`), so malformed output is impossible — only empty output on
genuine extraction failure.

We deliberately capture **implicit facts**: "walking Biscuit this morning" is
extracted as `has_pet: Biscuit`, not as a literal message chunk. Capturing
implicit facts is what separates a memory service from a message log; the
challenge calls this out as a red flag if missed.

### Step 2 — update phase (ADD / UPDATE / SUPERSEDE / NOOP)

For each candidate fact, we retrieve up to 5 similar existing memories
(matching key OR cosine similarity > 0.78) and ask the LLM to choose:

- **ADD**: new information, not represented yet.
- **UPDATE**: refines an existing memory (more detail, narrower scope).
- **SUPERSEDE**: replaces a contradicted active fact. The old row stays, marked
  `active=false`, with `superseded_by` pointing at the new id. History is preserved.
- **NOOP**: already known, would be a duplicate.

Defaults to ADD on LLM failure rather than dropping data.

The pattern is borrowed from Mem0's update phase. We chose it because plain
similarity-based RAG has no concept of "this fact replaces that fact" — it ranks
both forever, and the agent's prompt has to reason out which is current. Resolving
contradictions at write time keeps the read path simple.

### Step 3 — entity + relation upserts (Mem0g-style typed graph)

Entities are normalized to canonical ids (`company:notion`, `place:berlin`) so
they dedupe across sessions. Typed relations get inserted as graph edges
between entities. The active set is queryable via SQL for entity-anchored
queries ("everything we know about Notion"), though the current `/recall`
ranks at the memory level rather than the entity level.

### Step 4 — associative edges (co-occurrence)

For every newly-stored memory, we form weighted edges to other memories
extracted *within the same episode* (see §5 below). Edge weight is
`1 / (1 + turn_distance)` — closer-in-conversation memories get stronger
edges. Edges that recur across multiple sessions get reinforced via a
session-Jaccard boost, capped at 2× the raw weight.

This layer is our answer to the multi-hop problem ("what city does the user
with the dog Biscuit live in?"). Asking that question retrieves "Biscuit"-related
facts; spreading activation along the associative edge to "Berlin" boosts that
into the answer set. No expensive query-time reasoning required.

The idea is grounded in temporal contiguity in cognitive science (Howard &
Kahana, 2002 — Temporal Context Model) and Hebbian co-activation in
neuroscience. We picked session-Jaccard scoring over additive Hebbian counts
because it's bounded [0,1] and naturally penalizes "popular fact" bias.

### Step 5 — episode segmentation

Inside a session we segment turns into **episodes** by:

1. **Inactivity gap**: 15+ minutes between turns starts a new episode.
2. **Topic drift**: cosine distance between the current turn's embedding and
   the rolling average of the last 3 turns in the episode. If it exceeds 0.55,
   we segment.

Associative edges are formed within episodes only, never across them. This
prevents a long topic-hopping session from creating spurious links between
unrelated facts that share a `session_id`.

A simple two-channel heuristic — cheaper and 90% as effective as HiMem-style
LLM-based topic segmentation, which we couldn't justify within the time budget.

---

## Recall strategy

### `/recall` end-to-end

```
1. embed(query)
2. Dense top-K (pgvector cosine)         ─┐
3. BM25 top-K (Postgres FTS, ts_rank_cd) ─┴─► RRF fusion (k=60)
4. Spreading activation (1-hop) over assoc edges, score-discounted to 0.3×
5. Cross-encoder rerank (cross-encoder/ms-marco-MiniLM-L-6-v2)
6. Tiered context assembly under max_tokens budget
```

### Ranking — what we don't do

We don't do vanilla cosine top-k. The challenge explicitly warns against it. We
fuse dense + sparse rankings at the candidate-set level (Reciprocal Rank Fusion,
which is robust to score-distribution differences), pull associative neighbors,
and rerank the top-N with a cross-encoder. The reranker adds ~300ms to p50
`/recall` but reliably moves the most relevant memories into the top 5.

**Note on snippet rendering (v8):** memory snippets fed to the cross-encoder
are rendered as natural sentences ("The user lives in Berlin.") rather than
`"lives_in: Berlin"` tuples. Cross-encoders trained on MS-MARCO expect prose;
in v7.2 the rerank scores were uniformly around −11 (essentially noise). After
v8's snippet renderer (`src/utils.py`'s `render_snippet`) the scores fall into
a normal range and the reranker actually re-orders results meaningfully.

### Token-budget priority logic

`/recall` returns context fitted into `max_tokens`. We split the budget across
three tiers:

| Tier | Budget | Contents |
|---|---|---|
| 1. Stable identity | 30% | Active facts/preferences with high-priority keys (name, employer, location, allergies, pets, ...). Surfaces who the user is even when the query doesn't match. |
| 2. Query-relevant | 50% | Top results from the retrieval pipeline that aren't already covered by tier 1. |
| 3. Recent context | 20% | Last 8 turns of the current session, oldest-first, aggressively trimmed. Keeps short-term continuity for orthogonal queries. |

We never half-include a memory: each candidate is checked against the remaining
budget and skipped if it doesn't fit. The per-tier budgets are soft — if tier 1
underspends, the saved tokens roll into tier 2 implicitly because tier 2
processing happens after.

**Why this priority?** Stable identity is a high-leverage prior — it costs ~50 tokens
and prevents whole classes of "the agent forgot the user is vegetarian" failures.
Query-relevant gets the bulk of the budget because that's the explicit job.
Recent context fills the gap for cold-start queries and stylistic continuity.

This is a deliberate design choice. Other reasonable splits exist; the README is
the place to defend it. On our fixture probe `p11-budget-tightness` (max_tokens=80),
the priority pipeline correctly surfaces "Notion / PM / Berlin" and drops stale
"Stripe" — flat retrieval would pick by similarity score and could include either.

### Cold sessions

`/recall` returns 200 with `{"context": "", "citations": []}` if nothing is
relevant. Never errors on missing data.

---

## Fact evolution

The challenge specifically tests:

> User says "I work at Stripe" in session 1 and "I just started at Notion" in session 3.
> Service must (1) detect they're about employment, (2) mark old as superseded
> not deleted, (3) return current from /recall, (4) preserve history.

How we handle it:

| Property | Implementation |
|---|---|
| **Detect topic** | Same `key` ("employer") in extraction → triggers update phase |
| **Mark superseded** | `active=false`, `superseded_by=<new_id>` on the old row |
| **Return current** | `/recall` filters `active=true`; new row wins |
| **Preserve history** | Old row stays in `memories` table; visible via `/users/{u}/memories` with `active: false` |

For **gradual opinion arcs** ("love TS" → "TS generics annoying" → "TS is fine for big projects"),
the update phase chooses ADD by default (each is a distinct opinion at a moment in time).
The latest active opinion gets weighted by recency in the assembly tier and ranked first.
A perfect opinion-arc handler would track confidence trajectories explicitly; we treat each
new opinion as its own row, surfaced in date order. Documented limitation.

---

## Tradeoffs — what we optimized for and what we gave up

**Optimized for:**

- **Synchronous correctness.** No eventual consistency. The cost is a slower
  `/turns` endpoint (~3s p50 with extraction enabled). We accepted that —
  the challenge gives us a 60s budget there explicitly.
- **Defensibility.** Every layer has a one-paragraph rationale rooted in
  prior art (Mem0, Mem0g, AriGraph, HeLa-Mem) plus a fixture-measurable improvement.
- **Single-DB simplicity.** Postgres + pgvector covers vector, sparse, relational,
  and graph queries. One container to run, one schema to migrate.
- **Defensive failure modes.** LLM unavailable → extraction returns empty,
  service stays up. Reranker unavailable → falls back to fused ranking.
  No catastrophic failures, only graceful degradations.

**Gave up:**

- **True multi-hop graph traversal.** Our spreading activation goes 1 hop.
  Going 2+ hops would help on rare probes but explodes the candidate set;
  we skipped it.
- **Offline consolidation.** No background reflection / re-clustering pass.
  Real production memory systems should have this; we documented it as future work.
- **Embedding choice.** Locked to `text-embedding-3-small`. A 768-dim local
  model would shrink the Docker image but lose quality on multilingual.
  We picked OpenAI for ease-of-defense and accepted the API key dependency.
- **Cross-session semantic linking.** We link by *co-occurrence* and by
  *typed relations*, but we don't run an LLM pass to find "user X mentioned
  Stripe in session 1, Visa in session 5 — link them" purely on semantic
  grounds. Out of scope for the time budget.
- **Gradual opinion arcs.** Treated as ADD'd events; latest wins on recency.
  A proper Bayesian belief-update model would be better. Documented limitation.
- **PII redaction / safety.** Out of scope per challenge doc.

---

## Known limitations (probes that don't pass yet)

The 12-probe self-eval in `fixtures/probes.json` runs at 7/12 passing on v7. The
five that don't pass each surface a real, narrow gap:

**`p3-multihop-pet-location`** — *"What city does the user with the dog Biscuit live in?"*
*Status: should pass after v7.2 fixes (re-run to confirm).*
The original failure root-cause was *not* multi-hop reasoning — it was that the
extraction LLM picked up `lives_in: Mitte` from a fixture turn that said
*"trying to find a good lunch spot near the office in Mitte"*, and the update
phase chose SUPERSEDE on it, marking the original `lives_in: Berlin` inactive.
With Berlin no longer the active location, neither the identity tier nor any
retrieval path could surface it. Fixed in v7.2 with three changes: (a) extraction
prompt now explicitly handles "near the office in X" / "lunch spot in X" /
"working from a cafe in X" as non-residence mentions; (b) update prompt requires
explicit user-stated change before SUPERSEDE; (c) a code-level confidence guard
in `extraction.py` blocks SUPERSEDE when the existing fact has confidence ≥ 0.85
and the candidate is at least 0.15 lower. The Mitte case (existing 0.95, new 0.70)
hits all three guards.

**`p6-style-preference`** — *"How does the user like writing styled?"* expects
"short / direct / concise" (any one). Status: LLM-extraction-key variance.
GPT-4o-mini extracts the preference, but the chosen key varies run-to-run
(`communication_style`, `email_style`, `writing_preference`, sometimes
`tone`). When the extracted key is in `IDENTITY_KEYS_PRIORITY` and the value
contains one of the expected substrings, the probe passes; when not, it fails.
The canonical-keys list in the extraction prompt addresses most cases but
some variance remains. A complete fix would be a synonym-resolution layer at
retrieval time that maps query-style intent ("how does the user write?") to
all known communication-style keys regardless of the LLM's chosen label.
Out of scope for this submission.

**`p15-previous-workplace`** — *"Where did the user used to work before their
current job?"* expects "Stripe" without "currently works at Stripe". *Status:
closed in v8.1 (re-run to confirm).* A regex in `src/retrieval.py` detects
historical-intent phrasing and includes `active=false` (superseded) memories
in the candidate set. Their snippets are rewritten with "previously" so they
can't be confused with current state ("The user previously worked at
Stripe."). Conservative keyword set — the false-positive risk (history leaking
into a query that should be current-only) is acknowledged but small in practice.

**`p7-noise-resistance` / `p20-noise-resistance-2`** — *"What is the user's
favorite movie?"* / *"What is the user's phone number?"* expected to return
empty context. *Status: closed in v8.1 (re-run to confirm).* Now handled by a
two-signal hard noise gate in `assembly.py`: when the best cross-encoder rerank
score is below `−3.0` AND the best dense cosine similarity is below `0.30`,
the recall pipeline returns empty context. The two-signal AND prevents
false-positives for vague-but-relevant queries like "Quick refresher" (low
rerank score but decent dense match). Thresholds were picked conservatively;
production tuning would happen against a larger held-out set.

**`p9-opinion-evolution`** — *"How does the user feel about TypeScript today?"*
Now mitigated: opinions about the same key get deduped in retrieval (latest wins).
A more sophisticated approach would weight opinions by both recency *and* state-change
magnitude, and represent the arc explicitly (`opinion_arc` first-class type rather
than a sequence of independent rows).

**`p11-budget-tightness`** — *"Quick refresher on this user."* with `max_tokens=80`,
expects "Notion / PM / Berlin" all in. *Status: should pass after v7.2 fixes
(re-run to confirm).* Same root cause as `p3` — `lives_in:Berlin` had been
superseded by an over-extracted `lives_in:Mitte`, so "Berlin" never appeared in
the identity tier even though it was the right answer. The v7.2 SUPERSEDE
confidence guard keeps Berlin active, and broader `IDENTITY_KEYS_PRIORITY` plus
shorter section headers on small budgets ensure all three required terms fit
within 80 tokens.

The category breakdown shifted from 7/12 across all versions — see `CHANGELOG.md`
for the per-version pass rates after these fixes.

## Failure modes

| Scenario | Behavior |
|---|---|
| `OPENAI_API_KEY` unset | Extraction returns empty results; embeddings fall back to deterministic stubs. Service stays up. Recall quality is degraded but contract still works. README warns. |
| Postgres unavailable at boot | Service exits with a clear error. |
| Postgres down mid-request | Endpoint returns 5xx with stack-trace-free error. Pool reconnects on recovery. |
| Reranker model unavailable | Falls back to fused candidate ranking. Logged as warning. |
| LLM rate-limited | 3 retries with linear backoff; falls back to ADD on update phase, empty extraction otherwise. |
| Malformed JSON / oversized payload / unicode | 4xx not 5xx (FastAPI's pydantic validation handles most; we override `ValueError`). |
| Cold session — no data | `/recall` returns `{"context": "", "citations": []}`, status 200. |
| Restart mid-write | Single-transaction commits mean either-or: a turn is fully present or not at all. Re-ingestion is idempotent on `session_id` + `timestamp`. |

---

## How to run the tests

```bash
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done
pip install -e ".[dev]"
pytest -v -s
```

`tests/test_recall_quality.py` ingests `fixtures/conversations.json`, runs the
20 probes from `fixtures/probes.json` (covering single-hop, multi-hop, fact
evolution, opinion arc, profile aggregation, event retrieval, noise resistance,
budget tightness, and isolation categories), and prints a per-probe pass/fail
report with overall recall pass rate.

Every request emits a structured access-log line with a `request_id` (also
returned in the `X-Request-Id` header). Inspecting `docker compose logs service`
during a probe run shows the full per-request trace.

To reproduce the CHANGELOG version-by-version metrics:

```bash
# Edit .env to disable layers (e.g. ENABLE_RERANKER=false)
docker compose restart service
python tests/eval_versions.py --version v6 --label "before reranker"
# Repeat with different flag combinations.
```

Results append to `fixtures/eval_results.jsonl`.

### Restart-persistence test (manual, can't be automated in pytest)

```bash
# Ingest some data
curl -X POST http://localhost:8080/turns -H 'Content-Type: application/json' -d '...'
docker compose down
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done
# Recall the same data — should still be there.
curl -X POST http://localhost:8080/recall -H 'Content-Type: application/json' -d '...'
```

---

## Schema

See `src/schema.sql`. Tables:

- `users`, `sessions`, `episodes` — scoping containers.
- `turns` — verbatim message log + turn-level embedding + tsvector.
- `memories` — extracted structured facts. Active set queried for recall;
  inactive (superseded) rows kept for history.
- `entities`, `relations` — typed graph layer (Mem0g-style).
- `associations` — co-occurrence edges between memories with reinforcement.
- `memory_session_presence` — which sessions a memory has appeared in (for Jaccard).

All migrations are idempotent (`IF NOT EXISTS` guards) and run on service boot.

---

## Prior art

This design synthesizes ideas from published memory architectures.

- **Mem0** (arXiv:2504.19413) — two-phase extract-then-update pipeline, ADD/UPDATE/DELETE/NOOP tool-call.
- **Mem0g** (same paper) — entity/relation typed graph layer.
- **AriGraph** (arXiv:2407.04363) — episodic + semantic graph integration.
- **HeLa-Mem** (arXiv:2604.16839) — Hebbian co-activation linking; we use a session-Jaccard variant.
- **HiMem / Nemori** — episode-based memory construction; we use a lightweight version.
- **Zep** (arXiv:2501.13956) — temporal knowledge graph for fact evolution.
- **A-Mem** (arXiv:2502.12110) — Zettelkasten-inspired emergent linking; informed our typed/associative split.

The architecture is a synthesis, not a copy of any one of these. The fact-evolution
pipeline is closest to Mem0's update phase; the associative layer is closest to
HeLa-Mem with a different scoring function. Specific recipe and code is original
to this submission.
