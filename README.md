# askTube – YouTube AI Assistant

An AI-powered Chrome extension that lets you ask questions about any YouTube video using RAG (Retrieval-Augmented Generation) with Qdrant vector search and Google Gemini.

## Quick Start

```bash
# 1. Create venv (uses Python 3.11)
python -m venv venv

# 2. Activate it
# PowerShell:
.\venv\Scripts\Activate.ps1
# cmd.exe:
.\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy .env and add your keys
copy .env.example .env

# 5. Start Qdrant only (backend runs on the host during development)
docker compose up -d qdrant

# 6. Run the backend
uvicorn backend.app.main:app --reload
```

Or run the whole stack in Docker (backend on `http://127.0.0.1:8000`):

```bash
docker compose up -d --build
```

## Deployment

Self-hosted **VPS + Docker** (Caddy automatic HTTPS → backend → Qdrant) and the
**Chrome Web Store** build are documented in [deploy/README.md](deploy/README.md).

```bash
cp .env.example .env          # set GEMINI_API_KEY, DOMAIN, ACME_EMAIL
docker compose --profile tls up -d --build
python -m scripts.package_extension --base-url https://api.example.com
# -> dist/asktube-extension-1.0.0.zip
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Service health + config snapshot |
| POST | `/api/videos/extract` | Extract video ID, metadata and timestamped transcript from a YouTube URL/ID |
| POST | `/api/videos/ingest` | Extract a video's transcript, chunk + embed it, and index it into Qdrant |
| GET | `/api/videos/{video_id}/index` | Whether a video is indexed and how many chunks it has |
| DELETE | `/api/videos/{video_id}/index` | Drop a video's indexed chunks (re-ingestable) |
| GET | `/api/videos` | List every indexed video (title + chunk count) |
| POST | `/api/chat` | Ask a question about an indexed video (RAG) with timestamp citations |
| POST | `/api/ask` | One-shot: ingest the video if needed, then answer (same response as `/api/chat`) |

Interactive docs: <http://localhost:8000/docs>

```bash
curl -X POST http://localhost:8000/api/videos/extract \
  -H "Content-Type: application/json" \
  -d "{\"video_url\": \"https://www.youtube.com/watch?v=dQw4w9WgXcQ\"}"

# index a video for retrieval (idempotent; add "force": true to re-index)
curl -X POST http://localhost:8000/api/videos/ingest \
  -H "Content-Type: application/json" \
  -d "{\"video_url\": \"https://www.youtube.com/watch?v=dQw4w9WgXcQ\"}"

# ask a question about the indexed video (requires a real GEMINI_API_KEY)
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"video_id\": \"dQw4w9WgXcQ\", \"question\": \"What is the chorus about?\", \"mode\": \"transcript_grounded\"}"

# one-shot: ingest if needed, then answer
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d "{\"video_id\": \"dQw4w9WgXcQ\", \"question\": \"What is the chorus about?\"}"

# list indexed videos / forget one
curl http://localhost:8000/api/videos
curl -X DELETE http://localhost:8000/api/videos/dQw4w9WgXcQ/index
```

Optional body fields: `languages` (e.g. `["en", "hi"]`) to override the default
language selection (manual captions before auto-generated, English preferred).

### Chat modes

`POST /api/chat` supports two modes (shared retrieval, different prompting):

- `transcript_grounded` (default) — answers strictly from the retrieved
  transcript excerpts; says so when the transcript does not cover the question.
- `contextual_deep_explanation` — the transcript is the primary source, but the
  model may add general knowledge to explain concepts more deeply (clearly
  separated from what the video says).

The answer contains `[n]` citation markers. Each entry in `citations` resolves
a marker to a timestamp (`time_label`, `start`, `end`) and a clickable link
(`https://youtu.be/<id>?t=<seconds>`); `sources` lists every excerpt that was
retrieved as context. To ask a **follow-up**, pass prior turns in `history`:

```json
{
  "video_id": "dQw4w9WgXcQ",
  "question": "and which lines exactly?",
  "mode": "transcript_grounded",
  "history": [
    {"role": "user", "content": "What does the chorus say?"},
    {"role": "assistant", "content": "The chorus says never gonna give you up..."}
  ]
}
```

Follow-ups are condensed into a standalone search query before retrieval, so
pronouns like "it" or "that part" still find the right chunks.

> **Note:** `GEMINI_API_KEY` in `.env` is a placeholder — replace it before using
> `/api/chat` (until then it returns `503 gemini_not_configured`). The model
> defaults to `GEMINI_MODEL=gemini-3.8-flash` (Google's current recommendation
> for new projects); switch to `gemini-3.5-flash-lite` for the cheapest option.
> Restart `uvicorn` after editing `.env` (settings are cached at startup).

### Gemini resilience

Transient capacity errors (`429`/`503`, "overloaded", "high demand", timeouts)
are retried with exponential backoff + jitter (`GEMINI_MAX_ATTEMPTS`,
`GEMINI_RETRY_DELAY`), then surfaced as **`503 gemini_overloaded`** (instead of
`502 gemini_request_failed`). Non-transient failures stay `502`. Set
`GEMINI_FALLBACK_MODEL` (e.g. `gemini-3.5-flash-lite`) to try a secondary model
once when the primary stays overloaded. Reasoning is tuned with
`GEMINI_THINKING_LEVEL` (LOW/MEDIUM/HIGH).

## Qdrant

By default the app talks to the Docker Qdrant server (`docker compose up -d qdrant`,
published on `127.0.0.1:6333`).
For local development without Docker, set `QDRANT_PATH` in `.env` to `:memory:`
or a folder path (embedded mode).

## Chrome extension

`extension/` is a Manifest V3 **side panel** (no build step — plain JS/CSS).
Load it unpacked:

1. Start the backend (see Quick Start).
2. Open `chrome://extensions` → enable **Developer mode** → **Load unpacked** →
   select the `extension/` folder.
3. Click the **askTube** toolbar icon while watching a YouTube video.

The panel detects the current video (watch/shorts/embed/live/youtu.be), shows
index status, and answers via `POST /api/ask` (ingest-if-needed). `[n]` citation
chips and source rows are **clickable and seek the video**; chat history is kept
per video in `chrome.storage.local`. Both chat modes and follow-up history are
supported, and the backend URL is configurable in the panel's Settings.
Any `chrome-extension://` origin is CORS-allowed automatically. See
`extension/README.md` for details.

## Evaluation (Phase 7)

Measure retrieval, citations and answer quality on a labeled JSONL dataset, and
compare both answer modes. See `evaluation/README.md` for the dataset schema.

```bash
# retrieval only (no Gemini calls; --ingest indexes the dataset videos first)
python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl --ingest --retrieval-only

# both modes + Gemini-as-judge, write JSON + Markdown reports
python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl \
  --mode both --judge --json reports/eval.json --markdown reports/eval.md

# tune retrieval: top_k and chunk-size sweeps (retrieval only, in memory)
python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl \
  --sweep-top-k 3,6,10 --sweep-chunking 800,1200,1600
```

Metrics: **recall@k, MRR, hit@k, precision@k** (retrieval), **citation
precision/recall + timestamp hit + unresolved markers** (citations), **keyword
recall** (lexical answer check) and **Gemini judge groundedness/relevance/
faithfulness** (1–5, `--judge`). The judge is optional and failures are recorded
per item instead of aborting the run.

## Tests

```bash
python -m pytest          # backend suite (YouTube/Gemini mocked, Qdrant in-memory)
node extension/test_content.js   # extension logic tests (browser APIs stubbed)
```


## Project Structure

```
askTube/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI entrypoint
│   │   ├── config.py         # Settings from .env
│   │   ├── api/               # Route handlers
│   │   ├── models/            # Pydantic schemas
│   │   ├── services/          # Business logic
│   │   ├── prompts/           # LLM prompt templates
│   │   └── evaluation/        # Phase 7: metrics, judge, sweeps, CLI
│   └── tests/                 # Pytest suite
├── evaluation/                # Labeled dataset (JSONL) + docs
├── extension/                 # Chrome Extension (Manifest V3 side panel)
│   └── store/                 # Web Store listing, privacy policy, checklist
├── deploy/                    # VPS deployment docs + Caddyfile
├── scripts/                   # Icon generation + Web Store packaging
├── Dockerfile                 # Backend image (model baked in)
├── docker-compose.yml         # qdrant + backend (+ caddy via --profile tls)
├── .github/workflows/ci.yml   # CI: pytest + extension tests
├── requirements.txt
├── .env.example
└── README.md
```
