"""FastAPI service (guide step 6): /ingest, /chat, /health."""

import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Adaptive Agentic RAG Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your Vercel domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatIn(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    from .ingest import ingest_files

    tmpdir = Path(tempfile.mkdtemp(prefix="rag_ingest_"))
    paths = []
    for f in files:
        dest = tmpdir / Path(f.filename).name
        dest.write_bytes(await f.read())
        paths.append(dest)
    try:
        return ingest_files(paths)
    except Exception as e:
        logging.exception("Ingest failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
def chat(body: ChatIn):
    from .agent import run_agent

    if not body.question.strip():
        raise HTTPException(status_code=422, detail="question is empty")
    try:
        r = run_agent(body.question)
        return {"answer": r["answer"], "steps": r["steps"], "sources": r["sources"]}
    except Exception as e:
        logging.exception("Chat failed")
        raise HTTPException(status_code=500, detail=str(e))
