"""Starlette ASGI application entrypoint for the Multi-Agent AI Intelligence Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.registry import AgentRegistry
from backend.api.routes import build_routes
from backend.config import FRONTEND_DIR, load_settings
from backend.database import Database
from backend.logging_config import setup_logging
from backend.security import SlidingWindowRateLimiter, extract_bearer_token
from backend.services.ai_model_service import AIModelService
from backend.services.conversation_service import ConversationService
from backend.services.data_service import DataAnalysisService
from backend.services.execution_monitor import ExecutionMonitor
from backend.services.file_service import FileService
from backend.services.image_service import ImageProcessingService
from backend.services.research_service import ResearchService
from backend.services.voice_service import VoiceProcessingService


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Applies per-token / per-IP sliding-window rate limiting to `/api/*` endpoints."""

    def __init__(self, app, limiter: SlidingWindowRateLimiter) -> None:
        super().__init__(app)
        self.limiter = limiter

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and not path.startswith("/api/health"):
            client_ip = request.client.host if request.client else "unknown"
            key = extract_bearer_token(request) or client_ip
            allowed, remaining = self.limiter.check(key)
            if not allowed:
                return JSONResponse(
                    {"error": "Rate limit exceeded. Please wait before sending more requests."},
                    status_code=429,
                )
            response = await call_next(request)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            return response
        return await call_next(request)


def create_app() -> Starlette:
    """Assemble services, database, agent registry, orchestrator, and routes."""
    settings = load_settings()
    logger = setup_logging(settings.log_level)

    db = Database()
    db.init_schema()

    ai_service = AIModelService(settings, db)
    file_service = FileService(settings, db)
    image_service = ImageProcessingService(ai_service)
    voice_service = VoiceProcessingService(ai_service, db)
    research_service = ResearchService()
    data_service = DataAnalysisService()
    conv_service = ConversationService(db)
    monitor = ExecutionMonitor()

    registry = AgentRegistry(
        db=db,
        ai_service=ai_service,
        image_service=image_service,
        voice_service=voice_service,
        research_service=research_service,
        data_service=data_service,
    )
    orchestrator = AgentOrchestrator(
        db=db,
        registry=registry,
        ai_service=ai_service,
        conv_service=conv_service,
        monitor=monitor,
    )

    @asynccontextmanager
    async def lifespan(app_instance: Starlette):
        logger.info("Multi-Agent AI Platform started (Groq=%s, HF=%s)", settings.groq_configured, settings.hf_configured)
        yield
        for task in list(app_instance.state.background_tasks):
            task.cancel()

    async def serve_spa(_request: Request) -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    routes = build_routes()
    if FRONTEND_DIR.exists():
        routes.append(Mount("/static", app=StaticFiles(directory=str(FRONTEND_DIR)), name="static"))
        routes.append(Route("/", serve_spa, methods=["GET"]))

    app = Starlette(debug=False, routes=routes, lifespan=lifespan)
    app.state.background_tasks = set()
    app.state.services = {
        "settings": settings,
        "db": db,
        "ai": ai_service,
        "files": file_service,
        "images": image_service,
        "voice": voice_service,
        "research": research_service,
        "data": data_service,
        "convs": conv_service,
        "monitor": monitor,
        "registry": registry,
        "orchestrator": orchestrator,
    }

    app.add_middleware(RateLimitMiddleware, limiter=SlidingWindowRateLimiter(settings.rate_limit_per_min))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()
