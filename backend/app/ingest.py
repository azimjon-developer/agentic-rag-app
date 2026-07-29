"""Multimodal ingestion (guide steps 2-3).

PDFs are read with PyMuPDF: page text is kept as-is, and every embedded image
is captioned by a vision model so diagrams/figures become searchable text.
Everything is chunked (1000 chars, 150 overlap), embedded, and upserted into Qdrant.
"""

import base64
import logging
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_vision_llm
from .vectorstore import get_vectorstore

log = logging.getLogger(__name__)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_IMAGE_BYTES = 5_000  # skip icons / decorations


def caption_image(png_bytes: bytes) -> str:
    """Ask the vision model to describe a diagram/figure so it becomes retrievable."""
    b64 = base64.b64encode(png_bytes).decode()
    msg = HumanMessage(content=[
        {"type": "text",
         "text": "Describe this figure/diagram from a document in 2-4 factual sentences. "
                 "Include any visible labels, axis names, numbers, or process steps."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ])
    return get_vision_llm().invoke([msg]).content.strip()


def _pdf_to_documents(path: Path) -> list[Document]:
    docs: list[Document] = []
    pdf = fitz.open(path)
    try:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={"source": path.name, "page": page_num, "type": "text"},
                ))
            for img in page.get_images(full=True):
                xref = img[0]
                try:
                    pix = fitz.Pixmap(pdf, xref)
                    if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    png = pix.tobytes("png")
                    if len(png) < MIN_IMAGE_BYTES:
                        continue
                    caption = caption_image(png)
                    docs.append(Document(
                        page_content=f"[Image on page {page_num}] {caption}",
                        metadata={"source": path.name, "page": page_num, "type": "image"},
                    ))
                except Exception as e:  # never let one bad image kill the ingest
                    log.warning("Skipping image xref=%s on page %s: %s", xref, page_num, e)
    finally:
        pdf.close()
    return docs


def _text_to_documents(path: Path) -> list[Document]:
    return [Document(page_content=path.read_text(encoding="utf-8", errors="ignore"),
                     metadata={"source": path.name, "type": "text"})]


def load_files(paths: Iterable[Path]) -> list[Document]:
    docs: list[Document] = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() == ".pdf":
            docs.extend(_pdf_to_documents(p))
        else:
            docs.extend(_text_to_documents(p))
    return docs


def ingest_files(paths: Iterable[Path]) -> dict:
    """Load -> chunk -> embed -> store. Returns a small report."""
    docs = load_files(paths)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                              chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    if chunks:
        get_vectorstore().add_documents(chunks)
    return {
        "files": [Path(p).name for p in paths],
        "documents": len(docs),
        "chunks": len(chunks),
        "image_captions": sum(1 for d in docs if d.metadata.get("type") == "image"),
    }
