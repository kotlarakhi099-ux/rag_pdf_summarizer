import os

from dotenv import load_dotenv

load_dotenv(override=True)

from pydantic_ai import Agent
from app.schemas import ClassificationResult, SummaryResult

MODEL_NAME = os.getenv("AI_MODEL", "google:gemini-3.8-flash")


classifier_agent = Agent(
    MODEL_NAME,
    output_type=ClassificationResult,
    retries=2,
    system_prompt=(
        "Classify customer support messages accurately. "
        "Escalate when there is data loss, outages, security issues, or angry churn risk."
    ),
)



summarizer_agent = Agent(
    MODEL_NAME,
    output_type=SummaryResult,
    retries=2,
    system_prompt=(
        "Summarize study or meeting notes concisely. "
        "Separate factual takeaways, concrete action items, and unresolved questions."
    ),
)
