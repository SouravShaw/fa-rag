-- =====================================================================
-- EmbeddingGemma 2 (Ollama, multimodal 440m) Migration (008)
-- Switches `chunk_embeddings.embedding` from the legacy Google
-- `gemini-embedding-2` 1536-dim vector space to EmbeddingGemma 2's native
-- unified 768-dim text+image space.
--
-- `chunks` rows are immutable and untouched: re-embedding only rewrites
-- `chunk_embeddings` under the new `(embedding_model, embedding_version)`
-- lock (`embeddinggemma-2:440m`, `v1_eg2_440m_768_multimodal`). Legacy
-- Gemini vectors are deleted because pgvector column dimensionality is
-- fixed and the two spaces are not comparable; rerun
-- `fa-rag embed-concepts` / `fa-rag embed-filings` to backfill.
-- =====================================================================

-- 1. Drop the 1536-dim HNSW index before resizing the vector column.
DROP INDEX IF EXISTS idx_chunk_emb_hnsw;

-- 2. Remove legacy Gemini vectors (incomparable space; chunks are preserved).
DELETE FROM chunk_embeddings
WHERE embedding_model = 'gemini-embedding-2';

-- 3. Resize the unified text+image vector column to EmbeddingGemma 2's 768 dims.
ALTER TABLE chunk_embeddings
    ALTER COLUMN embedding TYPE VECTOR(768);

-- 4. Recreate the HNSW cosine index at the new dimensionality.
CREATE INDEX IF NOT EXISTS idx_chunk_emb_hnsw
    ON chunk_embeddings USING hnsw (embedding vector_cosine_ops);
