# AI Technical Training Projects & Multi-Agent Intelligence Platform

This workspace contains **seven independent Python applications** sharing a **single global `.env` file** at the repository root (`HF_API_KEY` for Projects 01–03, `GROQ_API_KEY` for Projects 04–06, and both providers for Project 07).

## Projects Overview

### Hugging Face Projects (Shared `HF_API_KEY`)
| Folder | Topic | Key Concepts Covered |
| :--- | :--- | :--- |
| [`01_ai_chatbot/`](./01_ai_chatbot/README.md) | **AI Chatbot** | HF API key loading, live token authentication (`whoami`), streaming replies, sliding-window history, JSON/MD export |
| [`02_ai_content_creator/`](./02_ai_content_creator/README.md) | **AI Content Creator** | Token estimation & budgeting, prompt compression, extractive context pruning, before/after token savings |
| [`03_ai_quiz_generator/`](./03_ai_quiz_generator/README.md) | **AI Quiz Generator** | Prompt engineering (role framing, Bloom's taxonomy, few-shot, negative constraints), Pydantic JSON validation & self-repair |

### Groq Projects (Shared `GROQ_API_KEY`)
| Folder | Topic | Key Concepts Covered |
| :--- | :--- | :--- |
| [`04_resume_analyzer/`](./04_resume_analyzer/README.md) | **Resume Analyzer** | PDF/TXT resume parsing, Groq JSON-mode ATS scoring & JD matching, bullet rewrites, grounded Career Coach chatbot |
| [`05_personal_assistant/`](./05_personal_assistant/README.md) | **Personal Assistant** | Groq native function/tool calling, persistent JSON task & note board, daily briefings |
| [`06_educational_chatbot/`](./06_educational_chatbot/README.md) | **Educational Chatbot** | Pedagogical prompt engineering (Socratic, Step-by-Step, Debugger, Exam Coach), adaptive levels, study notes export |

### Multi-Agent Platform (Shared `GROQ_API_KEY` + `HF_API_KEY`)
| Folder | Topic | Key Concepts Covered |
| :--- | :--- | :--- |
| [`07_multi_agent_platform/`](./07_multi_agent_platform/README.md) | **Multi-Agent AI Intelligence Platform** | Full-stack Starlette REST + WebSocket/SSE backend, SQLite persistence, 7 specialized agents (Research, Coding, Image OCR/Vision, Voice STT/TTS, Data Analysis, Writing, General), Parallel & Sequential Orchestrator, SaaS Dashboard |

---

## 1. Global `.env` Setup

Open the root [`.env`](./.env) file and configure your keys:

```env
# Hugging Face (Projects 01-03 & fallback for 07)
HF_API_KEY=hf_your_actual_token_here
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct

# Groq (Projects 04-07) — Get a key at https://console.groq.com/keys
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

---

## 2. Manual Dependency Installation (Terminal)

Activate `.venv` and install/update dependencies manually:

```powershell
cd C:\Users\nakul\Documents\AI_101226
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 3. Running Any Project

```powershell
# Hugging Face projects
streamlit run 01_ai_chatbot/app.py
streamlit run 02_ai_content_creator/app.py
streamlit run 03_ai_quiz_generator/app.py

# Groq projects
streamlit run 04_resume_analyzer/app.py
streamlit run 05_personal_assistant/app.py
streamlit run 06_educational_chatbot/app.py

# Multi-Agent AI Intelligence Platform (Project 07)
cd 07_multi_agent_platform
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
