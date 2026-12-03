# askTube evaluation (Phase 7)

Measure how well the RAG pipeline **retrieves**, **cites** and **answers**, and
compare the two answer modes. Everything is offline except the optional Gemini
judge and (for `--ingest` / chunking sweeps) YouTube transcript fetching.

## Quick start

```bash
# retrieval only (no Gemini calls; needs the video indexed)
python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl --retrieval-only

# both modes + Gemini judge, write a report
python -m backend.app.evaluation \
  --dataset evaluation/dataset.example.jsonl \
  --mode both --judge \
  --json reports/eval.json --markdown reports/eval.md

# tune retrieval: top_k sweep and chunk-size sweep (retrieval only)
python -m backend.app.evaluation \
  --dataset evaluation/dataset.example.jsonl \
  --sweep-top-k 3,6,10 --sweep-chunking 800,1200,1600

# ingest the dataset's videos first (fresh store)
python -m backend.app.evaluation --dataset evaluation/dataset.example.jsonl --ingest --retrieval-only
```

The backend must be configured the same way as the app (`QDRANT_PATH`/Qdrant,
embedding model, `.env`). For a quick local run:
`$env:QDRANT_PATH=":memory:"` — but then ingest in the same process (`--ingest`).

## Dataset format (JSONL)

One object per line; blank lines and `#` comments are ignored. `video_id`
accepts a bare ID or any YouTube URL.

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique item ID |
| `video_id` | yes | Video the question is about |
| `question` | yes | Natural-language question |
| `answerable` | no (default `true`) | `false` = transcript does not cover it |
| `relevant_windows` | for retrieval metrics | `[{"start": 15, "end": 40}]` in seconds |
| `relevant_chunk_ids` | alternative | Explicit `"<video_id>#<n>"` IDs |
| `keywords` | no | Phrases the answer should contain (case-insensitive) |
| `reference_answer` | no | Ideal answer for humans and the judge |
| `notes` | no | Free text |

At least one of windows / chunk IDs / keywords / reference answer is required
for answerable items. Unanswerable items skip retrieval metrics.

## Metrics

**Retrieval** (needs windows or chunk IDs):

- `Recall@k` — fraction of labeled relevant windows/IDs covered by the top-k hits
- `MRR` — reciprocal rank of the first relevant hit (0 if none)
- `Hit@k` — did any relevant chunk appear in the top k
- `Precision@k` — fraction of retrieved chunks that are relevant

**Citations** (from the answer):

- `Citation precision` — fraction of cited excerpts that are relevant
- `Citation recall` — fraction of relevant windows/IDs covered by citations
- `Timestamp hit` — at least one citation points at a relevant moment
- `Unresolved markers` — `[n]` markers in the answer that resolve to nothing

**Answers:**

- `Keyword recall` — fraction of expected phrases present (cheap lexical check)
- `Judge groundedness / relevance / faithfulness / overall` — Gemini rubric (1–5),
  enabled with `--judge`. A failed judge call is recorded per item, never fatal.

## Modes

`--mode both` evaluates `transcript_grounded` and
`contextual_deep_explanation` on the same retrieval results, so the summary table
is a direct comparison. `--mode transcript_grounded` runs only one.

## Tuning

- `--sweep-top-k 3,6,10` — retrieval-only, reuses the indexed store.
- `--sweep-chunking 800,1200,1600` — rebuilds chunks in memory from each video's
  transcript and ranks by cosine similarity; no re-indexing. Overlap defaults to
  15% of the chunk size.

## Adding your own videos

1. Add items with accurate `relevant_windows` (watch the video and note times).
2. `--ingest` once (or `POST /api/videos/ingest`), then evaluate.
