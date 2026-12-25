from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior

from app.agents import classifier_agent, summarizer_agent
from app.rag import ask_pdf, rag_store
from app.schemas import (
    AskPdfRequest,
    ClassificationResult,
    ClassifyRequest,
    IngestResponse,
    RagAnswer,
    SummarizeRequest,
    SummaryResult,
)

app = FastAPI(title="AI Workspace API", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/classify", response_model=ClassificationResult)
async def classify_message(payload: ClassifyRequest) -> ClassificationResult:
    try:
        result = await classifier_agent.run(payload.message)
        return result.output
    except ModelAPIError as exc:
        raise HTTPException(
            status_code=503,
            detail="Upstream AI model temporarily unavailable",
        ) from exc
    except UnexpectedModelBehavior as exc:
        raise HTTPException(
            status_code=502,
            detail="Model failed schema validation",
        ) from exc


@app.post("/summarize", response_model=SummaryResult)
async def summarize_notes(payload: SummarizeRequest) -> SummaryResult:
    prompt = (
        f"Keep key_takeaways to at most {payload.max_bullets} items.\n\n"
        f"Notes:\n{payload.notes}"
    )
    try:
        result = await summarizer_agent.run(prompt)
        return result.output
    except ModelAPIError as exc:
        raise HTTPException(
            status_code=503,
            detail="Upstream AI model temporarily unavailable",
        ) from exc
    except UnexpectedModelBehavior as exc:
        raise HTTPException(
            status_code=502,
            detail="Model failed schema validation",
        ) from exc


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty")

    try:
        return await rag_store.ingest_pdf(filename=file.filename, pdf_bytes=pdf_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelAPIError as exc:
        raise HTTPException(
            status_code=503,
            detail="Upstream AI model temporarily unavailable",
        ) from exc


@app.post("/ask-pdf", response_model=RagAnswer)
async def ask_pdf_endpoint(payload: AskPdfRequest) -> RagAnswer:
    try:
        return await ask_pdf(
            question=payload.question,
            filename=payload.filename,
            top_k=payload.top_k,
        )
    except ModelAPIError as exc:
        raise HTTPException(
            status_code=503,
            detail="Upstream AI model temporarily unavailable",
        ) from exc
    except UnexpectedModelBehavior as exc:
        raise HTTPException(
            status_code=502,
            detail="Model failed schema validation",
        ) from exc
