from fastapi import FastAPI, HTTPException
from pydantic_ai.exceptions import UnexpectedModelBehavior
from app.agents import classifier_agent, summarizer_agent
from app.schemas import (
    ClassificationResult,
    ClassifyRequest,
    SummarizeRequest,
    SummaryResult,
)

app = FastAPI(title="AI Workspace API", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

@app.get("/")
async def root() -> dict[str, str]:
    return {"service": "AI Workspace API", "docs": "/docs"}



@app.post("/classify", response_model=ClassificationResult)
async def classify_message(payload: ClassifyRequest) -> ClassificationResult:
    try:
        result = await classifier_agent.run(payload.message)
        return result.output
    except UnexpectedModelBehavior as exc:
        raise HTTPException(status_code=502, detail="Model failed schema validation") from exc


@app.post("/summarize", response_model=SummaryResult)
async def summarize_notes(payload: SummarizeRequest) -> SummaryResult:
    prompt = (
        f"Keep key_takeaways to at most {payload.max_bullets} items.\n\n"
        f"Notes:\n{payload.notes}"
    )
    try:
        result = await summarizer_agent.run(prompt)
        return result.output
    except UnexpectedModelBehavior as exc:
        raise HTTPException(status_code=502, detail="Model failed schema validation") from exc
