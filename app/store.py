"""In-memory document store with chunking and TF-IDF retrieval (no external deps)."""
from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field

CHUNK_SIZE = 800      # target characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were will with what which who how when where why do does did".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split on paragraphs, packing them into ~size-character chunks with overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        # Hard-split paragraphs that are longer than a chunk.
        pieces = [para[i:i + size] for i in range(0, len(para), size - overlap)] if len(para) > size else [para]
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > size:
                chunks.append(current)
                current = current[-overlap:] + "\n\n" + piece if overlap else piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current.strip():
        chunks.append(current)
    return chunks


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str
    tf: Counter = field(default_factory=Counter)


@dataclass
class Document:
    id: str
    name: str
    chars: int
    chunk_count: int


class DocumentStore:
    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._chunks: list[Chunk] = []

    def add(self, name: str, text: str) -> Document:
        pieces = chunk_text(text)
        if not pieces:
            raise ValueError("The document has no readable text.")
        doc = Document(id=uuid.uuid4().hex[:12], name=name, chars=len(text), chunk_count=len(pieces))
        self._docs[doc.id] = doc
        for i, piece in enumerate(pieces):
            self._chunks.append(Chunk(doc.id, i, piece, Counter(tokenize(piece))))
        return doc

    def list(self) -> list[Document]:
        return list(self._docs.values())

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id]
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        return True

    def search(self, query: str, k: int = 4, doc_id: str | None = None) -> list[tuple[Chunk, float]]:
        """Rank chunks by TF-IDF cosine similarity to the query."""
        pool = [c for c in self._chunks if doc_id is None or c.doc_id == doc_id]
        q_terms = Counter(tokenize(query))
        if not pool or not q_terms:
            return []
        n = len(pool)
        df: Counter = Counter()
        for c in pool:
            df.update(c.tf.keys())

        def weight(term: str, tf: int) -> float:
            return (1 + math.log(tf)) * (math.log((n + 1) / (df[term] + 1)) + 1)

        q_vec = {t: weight(t, tf) for t, tf in q_terms.items() if t in df}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if not q_vec or q_norm == 0:
            return []

        scored: list[tuple[Chunk, float]] = []
        for c in pool:
            c_vec = {t: weight(t, tf) for t, tf in c.tf.items()}
            c_norm = math.sqrt(sum(v * v for v in c_vec.values())) or 1.0
            dot = sum(q_vec[t] * c_vec.get(t, 0.0) for t in q_vec)
            if dot > 0:
                scored.append((c, dot / (q_norm * c_norm)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
