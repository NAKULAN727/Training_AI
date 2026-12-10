"""Resume file parsing utilities (PDF, TXT, Markdown) and sample fixtures."""

from __future__ import annotations

from io import BytesIO
from typing import Tuple

SAMPLE_RESUME = """ALEXANDER CHEN
Python & Backend Developer | Bengaluru, India
Email: alex.chen@example.com | GitHub: github.com/alexchen

SUMMARY
Computer Science graduate with 1.5 years of experience building Python REST APIs,
automation scripts, and SQL-backed web services.

SKILLS
Languages: Python, SQL, JavaScript
Frameworks & Tools: FastAPI, Flask, Streamlit, Git, Docker, PostgreSQL, Pandas

EXPERIENCE
Junior Software Engineer — FinPulse Tech (Jul 2024 – Present)
- Built backend endpoints in FastAPI for user onboarding and transaction reporting.
- Worked on database queries in PostgreSQL and reduced report export issues.
- Assisted senior engineers with unit tests and deployment scripts.

PROJECTS
Smart Support Bot
- Created a chatbot using Python and a public LLM API to answer customer FAQs.
- Added basic prompt templates and deployed locally with Streamlit.

EDUCATION
B.Tech in Computer Science & Engineering (2024)
"""

SAMPLE_JD = """Role: AI & Python Application Engineer
Requirements:
- 1-3 years of experience in Python backend development (FastAPI or Flask).
- Hands-on experience integrating LLM APIs (Groq, OpenAI, or Hugging Face) with structured JSON outputs and prompt engineering.
- Strong understanding of REST API authentication, environment secret management (.env), and error handling.
- Experience with Pydantic data validation, unit testing (pytest), and Docker containerization.
- Bonus: Experience with RAG pipelines, vector databases, or Streamlit UI development.
"""


def extract_resume_text(uploaded_file) -> Tuple[str, str]:
    """Extract plain text from an uploaded Streamlit file (PDF, TXT, MD).

    Returns (extracted_text, status_note).
    """
    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()

    if filename.endswith((".txt", ".md")):
        return raw_bytes.decode("utf-8", errors="replace").strip(), f"Loaded text from {uploaded_file.name}"

    if filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF parsing requires `pypdf`. Install dependencies with `pip install -r requirements.txt` "
                "or paste your resume text directly."
            ) from exc

        reader = PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
        if not text:
            raise ValueError(
                "No selectable text was found in this PDF (it may be a scanned image). "
                "Please paste your resume text manually."
            )
        return text, f"Extracted {len(reader.pages)} page(s) from {uploaded_file.name}"

    raise ValueError(f"Unsupported file format: {uploaded_file.name}. Use PDF, TXT, or MD.")
