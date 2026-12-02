"""DocuChat: upload documents and ask questions about them using an LLM."""
from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

from . import llm
from .store import DocumentStore

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_SUFFIXES = {".txt", ".md", ".pdf"}
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="DocuChat", version="1.0.0")
store = DocumentStore()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_id: str | None = None


class Source(BaseModel):
    document: str
    chunk: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    llm_used: bool


def extract_text(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:  # corrupt or encrypted PDF
            raise HTTPException(422, f"Could not read the PDF: {exc}") from exc
    return data.decode("utf-8", errors="replace")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "documents": len(store.list())}


@app.get("/api/documents")
def list_documents() -> list[dict]:
    return [d.__dict__ for d in store.list()]


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)) -> dict:
    name = file.filename or "document"
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(415, "Only .txt, .md and .pdf files are supported.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")
    try:
        doc = store.add(name, extract_text(name, data))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return doc.__dict__


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> None:
    if not store.delete(doc_id):
        raise HTTPException(404, "Document not found.")


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if req.doc_id and not store.get(req.doc_id):
        raise HTTPException(404, "Document not found.")
    hits = store.search(req.question, k=4, doc_id=req.doc_id)
    if not hits:
        return AskResponse(
            answer="I could not find anything relevant in the uploaded documents.",
            sources=[],
            llm_used=False,
        )
    sources = [
        Source(document=store.get(c.doc_id).name, chunk=c.index + 1, score=round(s, 3), text=c.text)
        for c, s in hits
    ]
    try:
        answer = llm.ask_llm(req.question, [s.text for s in sources])
        used = True
    except llm.LLMUnavailable:
        answer = "No API key is set, so here are the most relevant excerpts instead. Set ANTHROPIC_API_KEY to get written answers."
        used = False
    except Exception as exc:  # network or API error
        raise HTTPException(502, f"The language model request failed: {exc}") from exc
    return AskResponse(answer=answer, sources=sources, llm_used=used)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
