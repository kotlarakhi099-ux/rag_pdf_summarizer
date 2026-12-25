import os
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.models.fallback import FallbackModel
from app.schemas import ClassificationResult, SummaryResult

PRIMARY_MODEL = os.getenv("AI_MODEL", "google-gla:gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("AI_FALLBACK_MODEL", "google-gla:gemini-2.5-flash")

model = FallbackModel(
    PRIMARY_MODEL,
    FALLBACK_MODEL,
    fallback_on=(ModelAPIError,),
)

classifier_agent = Agent(model, output_type=ClassificationResult, retries=2)
summarizer_agent = Agent(model, output_type=SummaryResult, retries=2)
