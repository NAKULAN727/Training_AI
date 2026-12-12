"""REST, SSE, and WebSocket route handlers for the Multi-Agent AI Platform."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend.security import (
    authenticate_request,
    extract_bearer_token,
    generate_session_token,
    hash_password,
    verify_password,
)
from backend.services.ai_model_service import AIConfigurationError

logger = logging.getLogger("multi_agent_platform.api")


class RegisterPayload(BaseModel):
    username: str = Field(..., min_length=2, max_length=40)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginPayload(BaseModel):
    identifier: str = Field(..., min_length=2)
    password: str = Field(..., min_length=1)


class ExecuteAgentsPayload(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    selected_agents: List[str] = Field(..., min_length=1)
    mode: str = Field(default="parallel")
    conversation_id: Optional[str] = None
    file_ids: List[str] = Field(default_factory=list)
    inline_csv: str = ""
    options: Dict[str, Any] = Field(default_factory=dict)
    async_mode: bool = True


class ChatPayload(BaseModel):
    message: str = Field(..., min_length=1, max_length=16000)
    conversation_id: Optional[str] = None
    selected_agents: List[str] = Field(default_factory=lambda: ["general"])
    mode: str = "single"
    file_ids: List[str] = Field(default_factory=list)
    inline_csv: str = ""
    options: Dict[str, Any] = Field(default_factory=dict)
    async_mode: bool = False


class AgentUpdatePayload(BaseModel):
    enabled: Optional[bool] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    max_tokens: Optional[int] = Field(default=None, ge=128, le=8192)
    system_prompt: Optional[str] = None


class SynthesizePayload(BaseModel):
    text: str = Field(..., min_length=1, max_length=3500)
    voice: Optional[str] = None


class SettingsUpdatePayload(BaseModel):
    default_provider: Optional[str] = None
    text_model: Optional[str] = None
    hf_text_model: Optional[str] = None
    vision_model: Optional[str] = None
    stt_model: Optional[str] = None
    tts_model: Optional[str] = None
    tts_voice: Optional[str] = None


def _services(obj: Any):
    return obj.app.state.services


def _require_user(request: Request) -> Dict[str, Any] | JSONResponse:
    user = authenticate_request(request, _services(request)["db"])
    if not user:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    return user


async def _parse_json(request: Request, model_cls):
    try:
        body = await request.json()
        return model_cls.model_validate(body), None
    except ValidationError as exc:
        return None, JSONResponse({"error": "Validation failed", "details": exc.errors()}, status_code=422)
    except Exception:  # noqa: BLE001
        return None, JSONResponse({"error": "Invalid JSON body."}, status_code=400)


# --- Health ---
async def health_check(request: Request) -> JSONResponse:
    svc = _services(request)
    runtime = svc["ai"].get_runtime_config()
    return JSONResponse(
        {
            "status": "ok",
            "agents_registered": len(svc["registry"].list_agents()),
            "groq_configured": runtime["groq_configured"],
            "hf_configured": runtime["hf_configured"],
        }
    )


# --- Auth ---
async def register(request: Request) -> JSONResponse:
    payload, err = await _parse_json(request, RegisterPayload)
    if err:
        return err
    db = _services(request)["db"]

    if db.get_user_by_username_or_email(payload.username) or db.get_user_by_username_or_email(payload.email):
        return JSONResponse({"error": "Username or email is already registered."}, status_code=409)

    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    user = db.create_user(
        user_id=user_id,
        username=payload.username.strip(),
        email=payload.email.strip(),
        password_hash=hash_password(payload.password),
    )
    token, expires_at = generate_session_token()
    db.create_session(token, user["id"], expires_at)
    return JSONResponse({"user": user, "token": token, "expires_at": expires_at}, status_code=201)


async def login(request: Request) -> JSONResponse:
    payload, err = await _parse_json(request, LoginPayload)
    if err:
        return err
    db = _services(request)["db"]
    user = db.get_user_by_username_or_email(payload.identifier)
    if not user or not verify_password(payload.password, user["password_hash"]):
        return JSONResponse({"error": "Invalid username/email or password."}, status_code=401)

    token, expires_at = generate_session_token()
    db.create_session(token, user["id"], expires_at)
    safe_user = {k: user[k] for k in ("id", "username", "email", "role", "created_at")}
    return JSONResponse({"user": safe_user, "token": token, "expires_at": expires_at})


async def logout(request: Request) -> JSONResponse:
    token = extract_bearer_token(request)
    if token:
        _services(request)["db"].delete_session(token)
    return JSONResponse({"status": "logged_out"})


async def auth_me(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    return JSONResponse({"user": user})


# --- Agents ---
async def list_agents(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    agents = _services(request)["registry"].list_agents()
    return JSONResponse({"agents": agents})


async def update_agent(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    agent_id = request.path_params["agent_id"]
    payload, err = await _parse_json(request, AgentUpdatePayload)
    if err:
        return err
    updated = _services(request)["registry"].update_agent_config(agent_id, payload.model_dump())
    if not updated:
        return JSONResponse({"error": f"Agent '{agent_id}' not found."}, status_code=404)
    return JSONResponse({"agent": updated})


async def execute_agents(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    payload, err = await _parse_json(request, ExecuteAgentsPayload)
    if err:
        return err

    orch = _services(request)["orchestrator"]
    try:
        meta = orch.create_execution_record(
            user_id=user["id"],
            prompt=payload.prompt,
            selected_agents=payload.selected_agents,
            mode=payload.mode,
            conversation_id=payload.conversation_id,
        )
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if payload.async_mode:
        task = asyncio.create_task(
            orch.run_execution(
                execution_id=meta["execution_id"],
                user_id=user["id"],
                conversation_id=meta["conversation_id"],
                prompt=payload.prompt,
                selected_agents=meta["selected_agents"],
                mode=meta["mode"],
                file_ids=payload.file_ids,
                inline_csv=payload.inline_csv,
                options=payload.options,
            )
        )
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)
        return JSONResponse({"status": "queued", **meta}, status_code=202)

    execution = await orch.run_execution(
        execution_id=meta["execution_id"],
        user_id=user["id"],
        conversation_id=meta["conversation_id"],
        prompt=payload.prompt,
        selected_agents=meta["selected_agents"],
        mode=meta["mode"],
        file_ids=payload.file_ids,
        inline_csv=payload.inline_csv,
        options=payload.options,
    )
    return JSONResponse({"status": execution.get("status"), "execution": execution})


# --- Chat ---
async def chat_endpoint(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    payload, err = await _parse_json(request, ChatPayload)
    if err:
        return err

    orch = _services(request)["orchestrator"]
    try:
        meta = orch.create_execution_record(
            user_id=user["id"],
            prompt=payload.message,
            selected_agents=payload.selected_agents,
            mode=payload.mode,
            conversation_id=payload.conversation_id,
        )
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if payload.async_mode:
        task = asyncio.create_task(
            orch.run_execution(
                execution_id=meta["execution_id"],
                user_id=user["id"],
                conversation_id=meta["conversation_id"],
                prompt=payload.message,
                selected_agents=meta["selected_agents"],
                mode=meta["mode"],
                file_ids=payload.file_ids,
                inline_csv=payload.inline_csv,
                options=payload.options,
            )
        )
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)
        return JSONResponse({"status": "queued", **meta}, status_code=202)

    execution = await orch.run_execution(
        execution_id=meta["execution_id"],
        user_id=user["id"],
        conversation_id=meta["conversation_id"],
        prompt=payload.message,
        selected_agents=meta["selected_agents"],
        mode=meta["mode"],
        file_ids=payload.file_ids,
        inline_csv=payload.inline_csv,
        options=payload.options,
    )
    return JSONResponse(
        {
            "conversation_id": meta["conversation_id"],
            "execution_id": meta["execution_id"],
            "reply": execution.get("final_output", ""),
            "execution": execution,
        }
    )


# --- Conversations ---
async def list_conversations(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    convs = _services(request)["db"].list_conversations(user["id"])
    return JSONResponse({"conversations": convs})


async def create_conversation(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    title = str(body.get("title") or "New Multi-Agent Session").strip()[:100]
    conv = _services(request)["db"].create_conversation(
        conv_id=f"conv_{uuid.uuid4().hex[:12]}",
        user_id=user["id"],
        title=title,
    )
    return JSONResponse({"conversation": conv}, status_code=201)


async def get_conversation(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    conv_id = request.path_params["conv_id"]
    conv = _services(request)["db"].get_conversation(conv_id, user["id"])
    if not conv:
        return JSONResponse({"error": "Conversation not found."}, status_code=404)
    return JSONResponse({"conversation": conv})


async def delete_conversation(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    conv_id = request.path_params["conv_id"]
    deleted = _services(request)["db"].delete_conversation(conv_id, user["id"])
    if not deleted:
        return JSONResponse({"error": "Conversation not found."}, status_code=404)
    return JSONResponse({"status": "deleted"})


# --- File Upload & Serving ---
async def upload_files(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    file_svc = _services(request)["files"]

    form = await request.form()
    items = form.getlist("files") or form.getlist("file")
    if not items:
        return JSONResponse({"error": "No file field provided in multipart form."}, status_code=400)

    stored = []
    try:
        for item in items:
            if not hasattr(item, "read"):
                continue
            raw = await item.read()
            rec = file_svc.store_bytes(
                user_id=user["id"],
                filename=getattr(item, "filename", "upload.bin"),
                raw_bytes=raw,
                content_type=getattr(item, "content_type", ""),
            )
            stored.append({**rec, "url": f"/api/files/{rec['id']}"})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse({"files": stored}, status_code=201)


async def list_files(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    cat = request.query_params.get("category")
    files = _services(request)["db"].list_uploaded_files(user["id"], category=cat)
    for f in files:
        f["url"] = f"/api/files/{f['id']}"
    return JSONResponse({"files": files})


async def get_file(request: Request) -> Response:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    file_id = request.path_params["file_id"]
    rec = _services(request)["db"].get_uploaded_file(file_id, user_id=user["id"])
    if not rec:
        return JSONResponse({"error": "File not found."}, status_code=404)
    path = Path(rec["file_path"])
    if not path.exists():
        return JSONResponse({"error": "Stored file missing on disk."}, status_code=404)
    return FileResponse(path, media_type=rec["mime_type"], filename=rec["original_name"])


# --- Image Analysis ---
async def analyze_images(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    svc = _services(request)
    content_type = request.headers.get("content-type", "")

    image_records: List[Dict[str, Any]] = []
    prompt = ""
    mode = "general"

    if "multipart/form-data" in content_type:
        form = await request.form()
        prompt = str(form.get("prompt") or "")
        mode = str(form.get("mode") or "general")
        uploads = form.getlist("images") or form.getlist("files") or form.getlist("file")
        try:
            for up in uploads:
                if not hasattr(up, "read"):
                    continue
                raw = await up.read()
                rec = svc["files"].store_bytes(
                    user_id=user["id"],
                    filename=getattr(up, "filename", "image.png"),
                    raw_bytes=raw,
                    content_type=getattr(up, "content_type", ""),
                )
                if rec["file_category"] != "image":
                    return JSONResponse({"error": f"'{rec['original_name']}' is not an image."}, status_code=400)
                image_records.append(rec)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        raw_ids = form.get("file_ids")
        if raw_ids:
            for fid in json.loads(str(raw_ids)):
                rec = svc["db"].get_uploaded_file(fid, user_id=user["id"])
                if rec and rec["file_category"] == "image":
                    image_records.append(rec)
    else:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"error": "Invalid request payload."}, status_code=400)
        prompt = str(body.get("prompt") or "")
        mode = str(body.get("mode") or "general")
        for fid in body.get("file_ids", []):
            rec = svc["db"].get_uploaded_file(fid, user_id=user["id"])
            if rec and rec["file_category"] == "image":
                image_records.append(rec)

    if not image_records:
        return JSONResponse({"error": "Upload or reference at least one image."}, status_code=400)

    try:
        result = await svc["images"].analyze_images(images=image_records, prompt=prompt, task_mode=mode)
        return JSONResponse({"analysis": result})
    except AIConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Image analysis failed")
        return JSONResponse({"error": f"Image analysis failed: {exc}"}, status_code=502)


# --- Voice Transcription & Synthesis ---
async def transcribe_voice(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    svc = _services(request)
    content_type = request.headers.get("content-type", "")

    audio_record = None
    language = None
    process_with_agent = False
    generate_tts = False

    if "multipart/form-data" in content_type:
        form = await request.form()
        language = str(form.get("language") or "").strip() or None
        process_with_agent = str(form.get("process_with_agent") or "false").lower() == "true"
        generate_tts = str(form.get("generate_tts") or "false").lower() == "true"
        up = form.get("audio") or form.get("file")
        if up and hasattr(up, "read"):
            try:
                raw = await up.read()
                audio_record = svc["files"].store_bytes(
                    user_id=user["id"],
                    filename=getattr(up, "filename", "recording.webm"),
                    raw_bytes=raw,
                    content_type=getattr(up, "content_type", ""),
                )
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
    else:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
        fid = body.get("file_id")
        language = body.get("language")
        process_with_agent = bool(body.get("process_with_agent", False))
        generate_tts = bool(body.get("generate_tts", False))
        if fid:
            audio_record = svc["db"].get_uploaded_file(fid, user_id=user["id"])

    if not audio_record or audio_record["file_category"] != "audio":
        return JSONResponse({"error": "A valid audio file is required."}, status_code=400)

    try:
        transcript = await svc["voice"].transcribe_file(audio_record, language=language)
        response_data: Dict[str, Any] = {
            "transcription": transcript,
            "audio_url": f"/api/files/{audio_record['id']}",
        }

        if process_with_agent and transcript.get("text"):
            meta = svc["orchestrator"].create_execution_record(
                user_id=user["id"],
                prompt=transcript["text"],
                selected_agents=["voice"],
                mode="single",
            )
            execution = await svc["orchestrator"].run_execution(
                execution_id=meta["execution_id"],
                user_id=user["id"],
                conversation_id=meta["conversation_id"],
                prompt=transcript["text"],
                selected_agents=["voice"],
                mode="single",
                file_ids=[audio_record["id"]],
                options={"generate_tts": generate_tts, "voice_language": language},
            )
            response_data["execution"] = execution
        return JSONResponse(response_data)
    except AIConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Voice transcription failed")
        return JSONResponse({"error": f"Transcription failed: {exc}"}, status_code=502)


async def synthesize_voice(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    payload, err = await _parse_json(request, SynthesizePayload)
    if err:
        return err

    try:
        tts = await _services(request)["voice"].synthesize_to_file(
            user_id=user["id"],
            text=payload.text,
            voice=payload.voice,
        )
        return JSONResponse({"tts": tts})
    except AIConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"Speech synthesis failed: {exc}"}, status_code=502)


# --- Executions & Real-Time Streams ---
async def list_executions(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    execs = _services(request)["db"].list_executions(user["id"])
    return JSONResponse({"executions": execs})


async def get_execution(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    exec_id = request.path_params["execution_id"]
    execution = _services(request)["db"].get_execution(exec_id, user_id=user["id"])
    if not execution:
        return JSONResponse({"error": "Execution not found."}, status_code=404)
    return JSONResponse({"execution": execution})


async def stream_execution_sse(request: Request) -> Response:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    exec_id = request.path_params["execution_id"]
    svc = _services(request)
    execution = svc["db"].get_execution(exec_id, user_id=user["id"])
    if not execution:
        return JSONResponse({"error": "Execution not found."}, status_code=404)

    monitor = svc["monitor"]

    async def event_gen():
        queue = monitor.subscribe(exec_id)
        try:
            yield f"data: {json.dumps({'type': 'snapshot', 'execution': execution})}\n\n"
            if execution["status"] in ("completed", "failed", "partial"):
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") == "execution_completed":
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            monitor.unsubscribe(exec_id, queue)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


async def ws_execution(websocket: WebSocket) -> None:
    svc = websocket.app.state.services
    token = websocket.query_params.get("token", "").strip()
    user = svc["db"].get_session_user(token) if token else None
    if not user:
        await websocket.close(code=4401)
        return

    exec_id = websocket.path_params["execution_id"]
    execution = svc["db"].get_execution(exec_id, user_id=user["id"])
    if not execution:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    monitor = svc["monitor"]
    queue = monitor.subscribe(exec_id)
    try:
        await websocket.send_json({"type": "snapshot", "execution": execution})
        if execution["status"] in ("completed", "failed", "partial"):
            return
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=25.0)
                await websocket.send_json(event)
                if event.get("type") == "execution_completed":
                    break
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    finally:
        monitor.unsubscribe(exec_id, queue)


# --- Settings & Models ---
async def get_settings(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    ai = _services(request)["ai"]
    return JSONResponse({"settings": ai.get_runtime_config(), "catalog": ai.list_available_models()})


async def update_settings(request: Request) -> JSONResponse:
    user = _require_user(request)
    if isinstance(user, JSONResponse):
        return user
    payload, err = await _parse_json(request, SettingsUpdatePayload)
    if err:
        return err
    updated = _services(request)["ai"].update_runtime_config(payload.model_dump())
    return JSONResponse({"settings": updated})


def build_routes() -> list:
    return [
        Route("/api/health", health_check, methods=["GET"]),
        Route("/api/auth/register", register, methods=["POST"]),
        Route("/api/auth/login", login, methods=["POST"]),
        Route("/api/auth/logout", logout, methods=["POST"]),
        Route("/api/auth/me", auth_me, methods=["GET"]),
        Route("/api/agents", list_agents, methods=["GET"]),
        Route("/api/agents/{agent_id}", update_agent, methods=["PUT"]),
        Route("/api/agents/execute", execute_agents, methods=["POST"]),
        Route("/api/chat", chat_endpoint, methods=["POST"]),
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", create_conversation, methods=["POST"]),
        Route("/api/conversations/{conv_id}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{conv_id}", delete_conversation, methods=["DELETE"]),
        Route("/api/files/upload", upload_files, methods=["POST"]),
        Route("/api/files", list_files, methods=["GET"]),
        Route("/api/files/{file_id}", get_file, methods=["GET"]),
        Route("/api/images/analyze", analyze_images, methods=["POST"]),
        Route("/api/voice/transcribe", transcribe_voice, methods=["POST"]),
        Route("/api/voice/synthesize", synthesize_voice, methods=["POST"]),
        Route("/api/executions", list_executions, methods=["GET"]),
        Route("/api/executions/{execution_id}", get_execution, methods=["GET"]),
        Route("/api/executions/{execution_id}/stream", stream_execution_sse, methods=["GET"]),
        Route("/api/settings", get_settings, methods=["GET"]),
        Route("/api/settings", update_settings, methods=["PUT"]),
        WebSocketRoute("/ws/executions/{execution_id}", ws_execution),
    ]
