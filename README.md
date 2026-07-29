# Adaptive Multimodal Agentic RAG Assistant

A document assistant that doesn't just retrieve and answer — it **decides**: it grades its own evidence, falls back to web search when the documents are weak, and checks its answer for hallucination before replying.

**Stack:** LangGraph · LangChain · Qdrant · FastAPI · Next.js — deployable entirely on free tiers.

## Architecture — the agentic decision graph

```
                 ┌──────────┐
                 │ question │
                 └────┬─────┘
                      ▼
                ┌──────────┐
                │ retrieve │  top-K from Qdrant
                └────┬─────┘
                      ▼
             ┌─────────────────┐
             │ grade documents │  LLM: keep only relevant chunks
             └───┬─────────┬───┘
        relevant │         │ weak / none
                 ▼         ▼
                 │   ┌────────────┐
                 │   │ web search │  Tavily fallback
                 │   └─────┬──────┘
                 ▼         ▼
                ┌────────────┐
                │  generate  │  answer + citations
                └─────┬──────┘
                      ▼
            ┌───────────────────┐
            │ grade generation  │  grounded? answers it?
            └──┬───────┬─────┬──┘
        useful │       │     │ not useful → web search
               ▼       │     └──────────────────┐
              END      │ not grounded           │
                       └──► regenerate (retry cap guarantees termination)
```

Every grader uses `llm.with_structured_output(YesNo)` so each decision is a reliable binary, and retry caps (`MAX_RETRIES=2`, `MAX_WEB_SEARCHES=1`) guarantee every run terminates.

## Ingest pipeline (multimodal)

```
Load (PyMuPDF: text + images) → Caption images (vision model) → Chunk (1000/150) → Embed → Store (Qdrant)
```

Images and diagrams inside PDFs are captioned by a vision model, so an image-only figure becomes searchable text.

## Repo layout

```
backend/
  app/
    config.py       # provider auto-detect (OpenAI or free Gemini), embeddings, dims
    vectorstore.py  # Qdrant — embedded (no server) or remote
    ingest.py       # multimodal PDF ingest + chunk + embed + store
    graders.py      # structured-output yes/no graders
    agent.py        # the LangGraph decision graph
    main.py         # FastAPI: /ingest, /chat, /health
  tests/            # routing tests (happy path, fallback, self-correction, termination)
  Dockerfile        # Hugging Face Spaces, port 7860
frontend/           # Next.js chat UI: live agent steps as pills + citations
eval/evaluate.py    # metrics harness
```

## Run locally

```bash
# 1. Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ONE key: OPENAI_API_KEY or GOOGLE_API_KEY
uvicorn app.main:app --reload --port 8000

# 2. Ingest a document
curl -F "files=@mydoc.pdf" http://localhost:8000/ingest

# 3. Ask
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "What does the diagram on page 3 show?"}'

# 4. Frontend
cd ../frontend
npm install
cp .env.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev                  # http://localhost:3000
```

Notes:
- Leave `QDRANT_URL` blank and Qdrant runs **embedded** — no server, no card.
- Without `TAVILY_API_KEY` the agent still works; the web fallback is simply disabled.
- Embedding dimensions differ per provider (OpenAI 1536, Gemini 768); the collection name is provider-specific so they never clash.

## Tests

```bash
cd backend
pip install pytest
pytest tests/ -v      # 8 routing tests, no API keys needed
```

## Deploy (free)

**Backend → Hugging Face Spaces (Docker):**
1. Create a Space, SDK = Docker. Push the `backend/` folder (the Dockerfile listens on **7860**).
2. In *Settings → Variables and secrets*, add `OPENAI_API_KEY` or `GOOGLE_API_KEY` (and optionally `TAVILY_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`).
3. Verify `https://<you>-<space>.hf.space/health` returns `{"status":"ok"}`.
   ⚠ Space storage is ephemeral — for persistent vectors use the free Qdrant Cloud tier and set `QDRANT_URL`.

**Frontend → Vercel:**
1. Import the repo, set root directory to `frontend/`.
2. Add env var `NEXT_PUBLIC_API_URL=https://<you>-<space>.hf.space`.
3. Deploy. In production, tighten the CORS `allow_origins` in `backend/app/main.py` to your Vercel domain.

## Evaluation — prove it works

Run the metrics harness after ingesting your corpus (edit `QUESTIONS` first):

```bash
python eval/evaluate.py
```

| Metric | How it's measured | Result |
|---|---|---|
| Retrieval hit rate | % of questions with a relevant chunk in top-K | *fill in* |
| Groundedness | % of answers fully supported by cited context | *fill in* |
| Answer relevance | % of answers that resolve the question | *fill in* |
| Refusal correctness | says "I don't know" when the answer isn't there | *fill in* |
| Latency | avg seconds per query | *fill in* |

**Experiments to run** (change one variable, rerun the harness):
1. Chunk size 500 vs 1000 vs 2000 (`CHUNK_SIZE` in `ingest.py`) → effect on hit rate.
2. `TOP_K` = 2 vs 4 vs 8 → precision vs noise.
3. With vs without document grading (bypass `grade_documents`) → groundedness delta.
4. With vs without web fallback (unset `TAVILY_API_KEY`) → coverage on out-of-document questions.

**Error analysis:** pick 3 wrong answers and trace which node failed — bad retrieval (chunking/top-K), grading dropped a good chunk, generation ignored the context, or web fallback added noise — and write one fix per failure.

## Submission checklist

- [x] Repo with `backend/` (agent + API) and `frontend/`
- [x] LangGraph agent runs; routing tested (happy path, web fallback, self-correction, termination)
- [x] Multimodal ingest (PDF images are captioned and searchable)
- [ ] Backend deployed (public `/health`) — do this on HF Spaces
- [ ] Frontend deployed on Vercel
- [x] README with architecture diagram + free-tier runbook
- [x] Evaluation harness + experiments + error-analysis template
