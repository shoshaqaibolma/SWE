-- ============================================================
-- Memory service schema. Single backing store: Postgres + pgvector.
--
-- Everything lives in one database so writes are transactional —
-- a turn, its extracted facts, and its associative edges all commit
-- atomically. This is the property /turns -> /recall consistency
-- depends on.
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- ----------------------------
-- Sessions and users
-- ----------------------------
CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    user_id      TEXT REFERENCES users(user_id) ON DELETE CASCADE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_turn_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

-- ----------------------------
-- Episodes (v5+)
-- An episode is a topically-coherent run of turns inside a session.
-- A session may contain N episodes. Co-occurrence edges are formed
-- *within* an episode, not across episode boundaries within a session.
-- ----------------------------
CREATE TABLE IF NOT EXISTS episodes (
    episode_id   BIGSERIAL PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    started_at   TIMESTAMPTZ NOT NULL,
    ended_at     TIMESTAMPTZ,
    summary      TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);

-- ----------------------------
-- Raw turns (the message log).
-- Stored verbatim for auditability and for future re-extraction
-- if the extraction prompt changes.
-- ----------------------------
CREATE TABLE IF NOT EXISTS turns (
    turn_id      TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    user_id      TEXT REFERENCES users(user_id) ON DELETE CASCADE,
    episode_id   BIGINT REFERENCES episodes(episode_id) ON DELETE SET NULL,
    -- Position within the episode (used for distance-weighted association).
    position     INTEGER NOT NULL DEFAULT 0,
    timestamp    TIMESTAMPTZ NOT NULL,
    messages     JSONB NOT NULL,        -- full original messages array
    flat_text    TEXT NOT NULL,         -- concatenated for FTS / embedding
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_user ON turns(user_id);
CREATE INDEX IF NOT EXISTS idx_turns_episode ON turns(episode_id);

-- v1 fallback: an embedding on the turn itself, for when extraction is disabled.
ALTER TABLE turns ADD COLUMN IF NOT EXISTS embedding vector(1536);
CREATE INDEX IF NOT EXISTS idx_turns_embedding ON turns
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Full-text search (used by the BM25 layer in v6).
ALTER TABLE turns ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', coalesce(flat_text, ''))) STORED;
CREATE INDEX IF NOT EXISTS idx_turns_tsv ON turns USING gin(tsv);

-- ----------------------------
-- Memories (extracted structured facts).
-- This is what /recall ranks over once extraction is enabled (v2+).
-- ----------------------------
CREATE TABLE IF NOT EXISTS memories (
    id            TEXT PRIMARY KEY,
    user_id       TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    type          TEXT NOT NULL,                 -- fact | preference | opinion | event | correction
    key           TEXT NOT NULL,                 -- e.g. "employer", "diet", "lives_in"
    value         TEXT NOT NULL,                 -- e.g. "Notion"
    confidence    REAL NOT NULL DEFAULT 0.8,
    source_session TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    source_turn   TEXT NOT NULL REFERENCES turns(turn_id) ON DELETE CASCADE,
    source_episode BIGINT REFERENCES episodes(episode_id) ON DELETE SET NULL,
    -- Supersession chain: when a newer fact contradicts this one,
    -- this row stays (active=false) and points to the new row's id.
    supersedes    TEXT REFERENCES memories(id),
    superseded_by TEXT REFERENCES memories(id),
    active        BOOLEAN NOT NULL DEFAULT true,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- Embedding of "key: value" for vector retrieval.
    embedding     vector(1536),
    -- FTS over rendered text "key value"
    tsv           tsvector
                  GENERATED ALWAYS AS (to_tsvector('english', coalesce(key, '') || ' ' || coalesce(value, ''))) STORED,
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);
CREATE INDEX IF NOT EXISTS idx_memories_user_active ON memories(user_id, active);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(type);
CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(user_id, key);
CREATE INDEX IF NOT EXISTS idx_memories_source_session ON memories(source_session);
CREATE INDEX IF NOT EXISTS idx_memories_source_episode ON memories(source_episode);
CREATE INDEX IF NOT EXISTS idx_memories_embedding ON memories
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_memories_tsv ON memories USING gin(tsv);

-- ----------------------------
-- Entities + typed relations (v3+, Mem0g-style typed graph).
-- Optional layer that lets us do entity-anchored queries
-- ("everything we know about Notion").
-- ----------------------------
CREATE TABLE IF NOT EXISTS entities (
    id            TEXT PRIMARY KEY,         -- normalized canonical id, e.g. "company:notion"
    user_id       TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    name          TEXT NOT NULL,            -- display name, e.g. "Notion"
    entity_type   TEXT NOT NULL,            -- person | company | place | concept | object | event
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding     vector(1536),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_entities_user ON entities(user_id);
CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_entities_embedding ON entities
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50);

CREATE TABLE IF NOT EXISTS relations (
    id              BIGSERIAL PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    subject_id      TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    predicate       TEXT NOT NULL,                -- employer_of, lives_in, has_pet, ...
    object_id       TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    memory_id       TEXT REFERENCES memories(id) ON DELETE SET NULL,
    confidence      REAL NOT NULL DEFAULT 0.8,
    active          BOOLEAN NOT NULL DEFAULT true,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(user_id, subject_id, predicate, object_id, active)
);
CREATE INDEX IF NOT EXISTS idx_relations_user ON relations(user_id);
CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_id);
CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object_id);

-- ----------------------------
-- Associative edges (v4+).
-- Co-occurrence-driven undirected weighted edges between memories.
-- Node A and B get an edge if they were extracted from the same episode,
-- weighted by intra-episode turn distance and reinforced across sessions.
-- ----------------------------
CREATE TABLE IF NOT EXISTS associations (
    id              BIGSERIAL PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    -- Use deterministic ordering (a_id < b_id lexicographically) so edges are unique.
    a_id            TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    b_id            TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    -- Number of distinct episodes/sessions where the pair co-occurred.
    cooccur_count   INTEGER NOT NULL DEFAULT 1,
    -- Sum of (1 / (1 + turn_distance)) across co-occurrences. Higher = closer in dialog.
    weight          REAL NOT NULL DEFAULT 0.0,
    -- Sessions that contributed to this edge (used for Jaccard).
    sessions        TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    last_seen       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(user_id, a_id, b_id),
    CHECK (a_id < b_id)
);
CREATE INDEX IF NOT EXISTS idx_assoc_user ON associations(user_id);
CREATE INDEX IF NOT EXISTS idx_assoc_a ON associations(a_id);
CREATE INDEX IF NOT EXISTS idx_assoc_b ON associations(b_id);
CREATE INDEX IF NOT EXISTS idx_assoc_weight ON associations(weight DESC);

-- ----------------------------
-- Per-user fact counts (used for PMI / Jaccard cross-session reinforcement).
-- ----------------------------
CREATE TABLE IF NOT EXISTS memory_session_presence (
    user_id      TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    memory_id    TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    PRIMARY KEY (memory_id, session_id)
);
CREATE INDEX IF NOT EXISTS idx_msp_user ON memory_session_presence(user_id);
CREATE INDEX IF NOT EXISTS idx_msp_session ON memory_session_presence(session_id);
