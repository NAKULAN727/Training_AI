# Project 4: AI Resume Analyzer & Career Coach (Groq API)

## Features
- **Global `.env` Integration**: Reads `GROQ_API_KEY` from the shared root `../.env`.
- **Multi-Format Resume Input**: Upload PDF (`pypdf`), TXT, or Markdown resumes—or paste text / load the built-in sample resume & JD.
- **Structured ATS Audit (JSON + Pydantic)**: Scores overall quality & JD keyword match, highlights missing skills, generates before/after bullet rewrites, and predicts interview questions.
- **Grounded Career Coach Chatbot**: Streaming Groq chat grounded in the candidate's resume, JD, and audit results.

## Run Manually
1. Add `GROQ_API_KEY=gsk_...` to `../.env`.
2. Install dependencies manually:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run:
   ```powershell
   streamlit run app.py
   ```
