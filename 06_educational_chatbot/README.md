# Project 6: AI Educational Chatbot (Groq API)

## Features
- **Global `.env` Integration**: Reads `GROQ_API_KEY` from `../.env`.
- **Pedagogical Teaching Modes**: Socratic Tutor, Step-by-Step Explainer, Code & Problem Debugger, and Exam & Interview Coach.
- **Adaptive Calibration**: Adjusts depth to Beginner, Undergraduate/Junior, or Advanced levels and supports Analogies, Code-First, or Theory styles.
- **Active Learning Actions & Export**: 1-click Simplify, Practice Problem, Mini-Quiz, Cheat Sheet, and downloadable Markdown study notes.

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
