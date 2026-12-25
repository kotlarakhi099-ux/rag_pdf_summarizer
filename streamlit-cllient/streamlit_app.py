import httpx
import streamlit as st

st.set_page_config(page_title="AI Workspace Client", layout="wide")


import os
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def get_api_base_url() -> str:
    try:
        url = st.secrets.get("API_BASE_URL", "")
    except StreamlitSecretNotFoundError:
        url = ""
    return (url or os.getenv("API_BASE_URL", "")).strip().rstrip("/")



def post_json(path: str, payload: dict, timeout: float = 60.0) -> dict:
    base_url = get_api_base_url()
    if not base_url:
        raise ValueError("Set API_BASE_URL in .streamlit/secrets.toml or the sidebar.")
    with httpx.Client(timeout=timeout) as client:
        response = client.post(f"{base_url}{path}", json=payload)
        response.raise_for_status()
        return response.json()


def post_pdf_question(pdf_file, question: str, timeout: float = 120.0) -> dict:
    base_url = get_api_base_url()
    if not base_url:
        raise ValueError("Set API_BASE_URL in .streamlit/secrets.toml or the sidebar.")
    files = {
        "file": (
            pdf_file.name,
            pdf_file.getvalue(),
            pdf_file.type or "application/pdf",
        )
    }
    data = {"question": question}
    with httpx.Client(timeout=timeout) as client:
        # Match this path/field signature to your FastAPI route (e.g. /ingest then /ask-pdf)
        response = client.post(f"{base_url}/ask-pdf", files=files, data=data)
        response.raise_for_status()
        return response.json()


st.title("AI Workspace — Render Client")

with st.sidebar:
    st.text_input(
        "Render Base URL",
        value=st.secrets.get("API_BASE_URL", ""),
        key="api_base_url",
        placeholder="https://your-service.onrender.com",
    )
    if st.button("Check /health"):
        try:
            with httpx.Client(timeout=60.0) as client:
                r = client.get(f"{get_api_base_url()}/health")
                r.raise_for_status()
                st.success(f"Healthy: {r.json()}")
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

tab_classify, tab_summarize, tab_pdf = st.tabs(["Classify", "Summarize", "PDF Q&A"])

with tab_classify:
    message = st.text_area("Support message", height=140, placeholder="Billing charged twice this month...")
    if st.button("Classify Message", type="primary"):
        try:
            result = post_json("/classify", {"message": message})
            st.json(result)
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text}")
        except Exception as exc:
            st.error(str(exc))

with tab_summarize:
    notes = st.text_area("Notes", height=180)
    max_bullets = st.slider("Max key takeaways", min_value=1, max_value=12, value=5)
    if st.button("Summarize Notes", type="primary"):
        try:
            result = post_json("/summarize", {"notes": notes, "max_bullets": max_bullets})
            st.json(result)
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text}")
        except Exception as exc:
            st.error(str(exc))

with tab_pdf:
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    question = st.text_input("Question about the PDF")
    if st.button("Ask PDF", type="primary"):
        if not uploaded_pdf or not question.strip():
            st.warning("Upload a PDF and enter a question first.")
        else:
            try:
                result = post_pdf_question(uploaded_pdf, question)
                st.json(result)
            except httpx.HTTPStatusError as exc:
                st.error(f"API error {exc.response.status_code}: {exc.response.text}")
            except Exception as exc:
                st.error(str(exc))
