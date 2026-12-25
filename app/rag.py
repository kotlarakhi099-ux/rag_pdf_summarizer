import asyncio
from dataclasses import dataclass
from io import BytesIO
import math
import os
from google import genai
from pydantic_ai import Agent
from pypdf import PdfReader
from app.schemas import IngestResponse, RagAnswer

CHAT_MODEL = os.getenv("AI_MODEL", "google:gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

rag_agent = Agent(
    CHAT_MODEL,
    output_type=RagAnswer,
    retries=2,
    system_prompt=(
        "Answer ONLY from the provided PDF context chunks. "
        "Include citations with exact source filename and page number. "
        "If the context does not contain the answer, set grounded=false and say so."
    ),
)


def _embed_texts(texts: list[str]) -> list[list[float]]:
    client = genai.Client()  # reads GOOGLE_API_KEY / GEMINI_API_KEY from env
    resp = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    embeddings = resp.embeddings or []
    return [list(emb.values) for emb in embeddings if emb.values is not None]


@dataclass
class ChunkRecord:
    chunk_id: str
    source: str
    page: int
    text: str
    embedding: list[float]


class InMemoryRagStore:
    def __init__(self) -> None:
        self.chunks: list[ChunkRecord] = []

    @staticmethod
    def _chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []
        out: list[str] = []
        start = 0
        while start < len(cleaned):
            end = min(start + size, len(cleaned))
            out.append(cleaned[start:end])
            if end == len(cleaned):
                break
            start = max(0, end - overlap)
        return out

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    async def ingest_pdf(self, filename: str, content: bytes) -> IngestResponse:
        reader = PdfReader(BytesIO(content))
        pieces: list[tuple[int, str]] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk in self._chunk_text(text):
                pieces.append((page_idx, chunk))

        if not pieces:
            return IngestResponse(
                filename=filename,
                pages_parsed=len(reader.pages),
                chunks_indexed=0,
            )

        texts = [chunk for _, chunk in pieces]
        vectors = await asyncio.to_thread(_embed_texts, texts)

        for i, ((page_num, chunk), vec) in enumerate(zip(pieces, vectors)):
            self.chunks.append(
                ChunkRecord(
                    chunk_id=f"{filename}:p{page_num}:{i}",
                    source=filename,
                    page=page_num,
                    text=chunk,
                    embedding=vec,
                )
            )

        return IngestResponse(
            filename=filename,
            pages_parsed=len(reader.pages),
            chunks_indexed=len(pieces),
        )

    async def search(self, query: str, top_k: int = 4) -> list[ChunkRecord]:
        if not self.chunks:
            return []
        q_vecs = await asyncio.to_thread(_embed_texts, [query])
        if not q_vecs:
            return []
        q_vec = q_vecs[0]
        scored = sorted(
            self.chunks,
            key=lambda c: self._cosine(q_vec, c.embedding),
            reverse=True,
        )
        return scored[:top_k]


rag_store = InMemoryRagStore()


async def ask_pdf(question: str, top_k: int = 4) -> RagAnswer:
    matches = await rag_store.search(question, top_k=top_k)
    if not matches:
        return RagAnswer(
            answer="No PDF chunks have been ingested yet.",
            grounded=False,
            citations=[],
        )

    context_blocks = "\n\n".join(
        f"[{m.source} | page {m.page}]\n{m.text}" for m in matches
    )
    prompt = f"Context:\n{context_blocks}\n\nQuestion:\n{question}"
    result = await rag_agent.run(prompt)
    return result.output
