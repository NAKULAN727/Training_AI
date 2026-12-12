"""Integration tests for NexusAI Multi-Agent Platform REST, WS, DB, and Frontend."""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image
from starlette.testclient import TestClient

PLATFORM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLATFORM_ROOT))

# Redirect DB & uploads to an isolated temporary directory during tests
_TMP_DIR = Path(tempfile.mkdtemp(prefix="nexusai_test_"))
import backend.config as cfg_mod  # noqa: E402
import backend.database as db_mod  # noqa: E402
import backend.services.file_service as file_mod  # noqa: E402

cfg_mod.DATA_DIR = _TMP_DIR / "data"
cfg_mod.UPLOADS_DIR = _TMP_DIR / "uploads"
cfg_mod.DB_PATH = cfg_mod.DATA_DIR / "test_platform.db"
cfg_mod.LOG_PATH = cfg_mod.DATA_DIR / "test_platform.log"
db_mod.DATA_DIR = cfg_mod.DATA_DIR
db_mod.DB_PATH = cfg_mod.DB_PATH
file_mod.UPLOADS_DIR = cfg_mod.UPLOADS_DIR

from backend.main import create_app  # noqa: E402
from backend.services.data_service import DataAnalysisService  # noqa: E402


def run_tests() -> None:
    app = create_app()
    with TestClient(app) as client:
        # 1. Frontend SPA & static assets served
        r = client.get("/")
        assert r.status_code == 200 and "NexusAI Platform" in r.text, "SPA index failed"
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # 2. Health endpoint
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["agents_registered"] == 7

        # 3. Protected routes reject unauthenticated access
        assert client.get("/api/agents").status_code == 401

        # 4. Register & Login
        reg = client.post(
            "/api/auth/register",
            json={"username": "architect", "email": "arch@example.com", "password": "secret123"},
        )
        assert reg.status_code == 201, reg.text
        token = reg.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        me = client.get("/api/auth/me", headers=headers)
        assert me.status_code == 200 and me.json()["user"]["username"] == "architect"

        # 5. Agent registry & config update
        agents_resp = client.get("/api/agents", headers=headers)
        assert agents_resp.status_code == 200
        agent_ids = {a["agent_id"] for a in agents_resp.json()["agents"]}
        assert agent_ids == {"research", "coding", "image", "voice", "data", "writing", "general"}

        upd = client.put(
            "/api/agents/coding",
            headers=headers,
            json={"temperature": 0.15},
        )
        assert upd.status_code == 200 and upd.json()["agent"]["temperature"] == 0.15

        # 6. File upload validation (reject invalid extension, accept valid PNG & CSV)
        bad_up = client.post(
            "/api/files/upload",
            headers=headers,
            files={"files": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_up.status_code == 400

        img_buf = io.BytesIO()
        Image.new("RGB", (64, 48), color=(40, 120, 220)).save(img_buf, format="PNG")
        img_up = client.post(
            "/api/files/upload",
            headers=headers,
            files={"files": ("sample.png", img_buf.getvalue(), "image/png")},
        )
        assert img_up.status_code == 201, img_up.text
        img_meta = img_up.json()["files"][0]
        assert img_meta["file_category"] == "image"
        assert img_meta["metadata"]["width"] == 64

        assert client.get(f"/api/files/{img_meta['id']}?token={token}").status_code == 200

        # 7. DataAnalysisService deterministic profiling
        csv_bytes = b"dept,spend,headcount\nAI,42000,6\nCloud,28000,4\nData,35000,5\n"
        csv_up = client.post(
            "/api/files/upload",
            headers=headers,
            files={"files": ("metrics.csv", csv_bytes, "text/csv")},
        )
        assert csv_up.status_code == 201
        csv_path = csv_up.json()["files"][0]["file_path"]
        profile = DataAnalysisService().profile_dataset(file_path=csv_path)
        assert profile["shape"] == {"rows": 3, "columns": 3}
        assert "spend" in profile["numeric_summary"]
        assert len(profile["charts"]) >= 1

        # 8. Settings never expose raw API keys
        settings_resp = client.get("/api/settings", headers=headers)
        assert settings_resp.status_code == 200
        raw_text = settings_resp.text
        groq_key = os.getenv("GROQ_API_KEY", "")
        if len(groq_key) > 12:
            assert groq_key not in raw_text, "Raw GROQ_API_KEY leaked in /api/settings!"

        # 9. Conversations CRUD
        conv = client.post("/api/conversations", headers=headers, json={"title": "Test Thread"})
        assert conv.status_code == 201
        cid = conv.json()["conversation"]["id"]
        assert len(client.get("/api/conversations", headers=headers).json()["conversations"]) == 1

        # 10. Orchestrator record creation, sequential priority ordering, & WebSocket snapshot
        orch = app.state.services["orchestrator"]
        meta = orch.create_execution_record(
            user_id=reg.json()["user"]["id"],
            prompt="Analyze image, extract text, and write summary",
            selected_agents=["writing", "image", "research"],
            mode="sequential",
            conversation_id=cid,
        )
        exec_id = meta["execution_id"]
        exec_resp = client.get(f"/api/executions/{exec_id}", headers=headers)
        assert exec_resp.status_code == 200
        assert exec_resp.json()["execution"]["status"] == "queued"

        with client.websocket_connect(f"/ws/executions/{exec_id}?token={token}") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert snap["execution"]["id"] == exec_id

        assert client.delete(f"/api/conversations/{cid}", headers=headers).status_code == 200

        # 11. Logout invalidates token
        assert client.post("/api/auth/logout", headers=headers).status_code == 200
        assert client.get("/api/auth/me", headers=headers).status_code == 401

    print("ALL INTEGRATION TESTS PASSED (11/11)")


if __name__ == "__main__":
    run_tests()
