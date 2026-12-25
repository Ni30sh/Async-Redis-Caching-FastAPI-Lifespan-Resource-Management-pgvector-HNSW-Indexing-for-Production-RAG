-- PostgreSQL pgvector HNSW reference schema for SmartRAG
-- Matches the 384-dimensional embeddings produced by sentence-transformers/all-MiniLM-L6-v2.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    page INTEGER,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW cosine-distance index
--   m: max bi-directional links per node (higher = better recall, more memory/slower build)
--   ef_construction: dynamic candidate list size during index build (higher = better recall, slower build)
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Query-time recall/latency tuning (default is 40; higher = better recall, slightly slower queries)
SET hnsw.ef_search = 100;

-- Example top-k cosine similarity query (replace $1 with a 384-d vector and $2 with top_k):
-- SELECT
--     chunk_id,
--     source,
--     page,
--     content,
--     metadata,
--     1 - (embedding <=> $1::vector) AS cosine_similarity
-- FROM document_chunks
-- ORDER BY embedding <=> $1::vector
-- LIMIT $2;
