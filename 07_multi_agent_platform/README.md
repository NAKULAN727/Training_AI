# Project 7: NexusAI — Multi-Agent AI Intelligence Platform

A full-stack Multi-Agent AI Orchestration & Multimodal Intelligence platform built with **Starlette (ASGI + REST + WebSockets + SSE)**, **SQLite**, **Groq / Hugging Face AI providers**, and a **responsive Dark/Light SaaS web dashboard**.

## Architecture

- **Backend (`backend/`)**
  - `config.py`: Loads API keys from the shared root `../.env` (`GROQ_API_KEY`, `HF_API_KEY`) without ever exposing secrets to the frontend.
  - `database.py`: SQLite schema (`users`, `user_sessions`, `platform_settings`, `agent_configs`, `conversations`, `messages`, `uploaded_files`, `executions`, `agent_responses`).
  - `security.py`: PBKDF2-HMAC-SHA256 password hashing, Bearer token auth, upload extension/size validation, and sliding-window rate limiting.
  - `services/`: `AIModelService` (with retries + token usage tracking), `ImageProcessingService`, `VoiceProcessingService`, `ResearchService`, `DataAnalysisService` (`pandas`/`numpy`), `FileService`, `ConversationService`, `ExecutionMonitor` (WebSocket/SSE pub-sub).
  - `agents/`: `AgentRegistry` + 7 configurable agents (`research`, `coding`, `image`, `voice`, `data`, `writing`, `general`) + `AgentOrchestrator` (`single`, `parallel`, `sequential` with agent-to-agent handoffs and final synthesis).
  - `api/routes.py`: Complete REST API + SSE + WebSocket endpoints.
- **Frontend (`frontend/`)**
  - `index.html`, `styles.css`, `app.js`: Single-page SaaS dashboard with Main Dashboard, Agent Selection Cards, AI Chat Interface, Drag-and-Drop Multi-Image Workspace, Microphone + Waveform Voice Workspace, Live Execution Monitor, Conversation History, and Settings & API Config.

## REST & Real-Time Endpoints

- `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `POST /api/auth/logout`
- `GET /api/agents`, `PUT /api/agents/{agent_id}`
- `POST /api/agents/execute`
- `POST /api/chat`
- `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{conv_id}`, `DELETE /api/conversations/{conv_id}`
- `POST /api/files/upload`, `GET /api/files`, `GET /api/files/{file_id}`
- `POST /api/images/analyze`
- `POST /api/voice/transcribe`, `POST /api/voice/synthesize`
- `GET /api/executions`, `GET /api/executions/{execution_id}`, `GET /api/executions/{execution_id}/stream` (SSE)
- `WS /ws/executions/{execution_id}`
- `GET /api/settings`, `PUT /api/settings`

## Run Manually

From `C:\Users\nakul\Documents\AI_101226`:

```powershell
.\.venv\Scripts\Activate.ps1
cd 07_multi_agent_platform
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open <http://127.0.0.1:8000> in your browser.
