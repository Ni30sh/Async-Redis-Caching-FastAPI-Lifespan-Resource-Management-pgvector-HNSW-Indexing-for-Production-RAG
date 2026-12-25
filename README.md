SmartRAG (Retrieval-Augmented Generation)

This repository contains a RAG pipeline with a CLI, web UI, FastAPI endpoint, and evaluation harness. It:

- loads TXT and PDF files from data/
- splits into chunks
- generates embeddings with SentenceTransformer
- stores vectors in a persistent ChromaDB store
- retrieves relevant chunks for your question
- uses the retrieved context to generate a natural-language answer with Groq (if GROQ_API_KEY is set)
- evaluates retrieval and generation with RAGAS


Project structure

- data/text_files – put .txt files here
- data/pdf – put .pdf files here
- data/vector_store – auto-created for Chroma persistence
- main.py – CLI entry point for the RAG app
- app.py – Flask web dashboard for chat UI
- api.py – FastAPI RAG API with lifespan-managed async Redis cache (`/ask`, `/answer`, `/health`)
- pgvector_schema.sql – PostgreSQL `pgvector` migration schema with 384-d HNSW cosine index
- evaluation/dataset.json – 10 evaluation questions, reference answers, and expected documents
- evaluation/documents/ – small corpus used by the evaluation harness
- evaluation/run_evaluation.py – retrieval, RAGAS scoring, CSV export, and weakest-question report
- tests/test_api.py – FastAPI lifespan and Redis cache endpoint tests


Prerequisites

- Python 3.11+
- Install dependencies:

  pip install -r requirements.txt


Optional: LLM (Groq)

Generated answers use Groq's `openai/gpt-oss-20b` model. Set your Groq API key in `.env` or as an environment variable. The app reads `.env` automatically. Without a key, the CLI shows a retrieved-context preview instead of generating an answer.

1) Create a `.env` file in the project root with:

  GROQ_API_KEY=your_key_here

2) Alternatively (Windows), you can set an environment variable:

  setx GROQ_API_KEY "your_key_here"

Restart your terminal after setting environment variables.


Run the CLI

1) Place documents:
   - TXT files in data/text_files
   - PDF files in data/pdf

2) Start the CLI:

  python main.py

3) Commands:
   - Ask any question directly
   - reindex – rebuild the vector index after adding files
   - exit – quit

The CLI answers using retrieved document context rather than fixed answers. For example, asking "What is the default request rate limit for the Northstar API?" should return that the limit is 120 requests per minute per account, with relevant retry information when available in the retrieved text.

Add your knowledge documents to `data/text_files` (`.txt`) or `data/pdf` (`.pdf`). The evaluation questions in `evaluation/dataset.json` are not knowledge documents and should not be placed in the production index. Run `reindex` after adding, removing, or changing documents; this rebuilds the index from the current data directories.


Run the Web Dashboard (Flask)

1) Start the Flask app:

  python app.py

2) In the browser:
   - Upload PDFs/TXTs from the sidebar (Add to Index)
   - Ask questions in the chat input
   - If GROQ_API_KEY is present, answers come from LLM; otherwise a context preview is shown


Run the FastAPI endpoint

Start Redis (optional — if unavailable, the API gracefully falls back to uncached retrieval):

  redis-server --daemonize yes

Start the API:

  uvicorn api:app --reload

The FastAPI `lifespan` context manager initializes a single shared `redis.asyncio.Redis` client (`max_connections=10`) and loads the ChromaDB/SentenceTransformer RAG pipeline into `app.state` at startup, then cleanly closes Redis with `await r.aclose()` on shutdown.

Send a question to `POST /ask` (or legacy alias `POST /answer`) as JSON:

  {"question": "What is the support team's weekday service window?", "top_k": 3}

Queries are normalized (`strip().lower()`), hashed with SHA-256 (including `top_k`), and checked in Redis before calling ChromaDB/Groq. Cache misses store the JSON response with a 15-minute TTL (`ex=900`). Responses include `answer`, `sources`, `cache_hit`, and `latency_ms`. Check service status at `GET /health`.

Optional environment variables:
- `REDIS_URL` (default: `redis://localhost:6379/0`)
- `REDIS_MAX_CONNECTIONS` (default: `10`)
- `CACHE_TTL_SECONDS` (default: `900`)

Cache latency benchmark (`POST /ask`, Redis 7.0.15, local `all-MiniLM-L6-v2` + ChromaDB with `GROQ_API_KEY` unset; live Groq calls add ~1–2s on misses):
- Cache miss: `cache_hit=false`, `latency_ms=67.25` (HTTP wall: `70.42 ms`)
- Cache hit:  `cache_hit=true`, `latency_ms=0.46` (HTTP wall: `1.89 ms`, normalized query: `0.43 ms`, Redis TTL `ex=900`)


ChromaDB vs. PostgreSQL pgvector HNSW Indexing

See `pgvector_schema.sql` for a reference PostgreSQL migration defining `document_chunks` with a `vector(384)` column (matching `all-MiniLM-L6-v2`), an HNSW cosine-distance index (`m = 16`, `ef_construction = 64`), and `SET hnsw.ef_search = 100;`.

- Exact search (sequential scan) guarantees 100% recall because it computes distance against every stored vector, but query latency grows linearly (`O(N)`) as the corpus scales.
- HNSW (Hierarchical Navigable Small World) builds a multi-layer proximity graph for sub-linear approximate nearest-neighbor search (`O(log N)`), trading a small amount of recall for dramatically lower query latency and better throughput alongside PostgreSQL transactions/JSONB filtering.
- Key tuning knobs:
  - `m` (default `16`): max bi-directional links per node — higher improves recall and graph connectivity at the cost of memory and index build time.
  - `ef_construction` (default `64`): candidate list size during index construction — higher produces a higher-quality graph (better recall) with slower builds.
  - `ef_search` (default `40`, set to `100` in `pgvector_schema.sql`): candidate list size at query time — can be tuned per session without rebuilding the index to trade latency for higher recall.


Run the evaluation

The bundled evaluation set contains 10 questions and its own small document corpus. Set `GROQ_API_KEY` in `.env` or your environment: Groq is used to generate answers and as the RAGAS judge. Then run:

  python evaluation/run_evaluation.py

For each question, the harness retrieves the top three chunks and calculates context precision, context recall, faithfulness, and answer relevancy. It saves the retrieved chunks, generated answers, and metric scores to `evaluation/results.csv`, then prints the two questions with the lowest average metric score. RAGAS scores can vary between runs. The evaluation uses a temporary ChromaDB store and does not change the app's persistent index.

Run the API test with:

  python -m pytest -q


Notes

- On first run, the app builds the vector index; subsequent runs reuse it.
- Without `GROQ_API_KEY`, generated answers are unavailable; the CLI shows a context preview, while API responses indicate that Groq is unavailable. The evaluation requires a key to generate answers and score them with RAGAS.
- You can safely delete data/vector_store to rebuild from scratch.

