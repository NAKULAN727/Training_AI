"""Voice processing service: Whisper STT transcription, voice command parsing, and TTS synthesis."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import UPLOADS_DIR
from backend.database import Database
from backend.services.ai_model_service import AIModelService


class VoiceProcessingService:
    """Manages audio transcription and text-to-speech output storage."""

    def __init__(self, ai_service: AIModelService, db: Database) -> None:
        self.ai_service = ai_service
        self.db = db

    async def transcribe_file(
        self,
        file_record: Dict[str, Any],
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe an uploaded audio file via Groq Whisper."""
        result = await self.ai_service.transcribe_audio(
            file_path=Path(file_record["file_path"]),
            language=language,
        )
        return {
            "file_id": file_record["id"],
            "filename": file_record["original_name"],
            **result,
        }

    async def synthesize_to_file(
        self,
        user_id: str,
        text: str,
        voice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synthesize text into a playable WAV file registered in uploaded_files."""
        if not text.strip():
            raise ValueError("Text for speech synthesis cannot be empty.")

        file_id = f"tts_{uuid.uuid4().hex[:12]}"
        user_dir = UPLOADS_DIR / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{file_id}.wav"
        dest = user_dir / stored_name

        tts_meta = await self.ai_service.synthesize_speech(
            text=text,
            output_path=dest,
            voice=voice,
        )

        record = self.db.save_uploaded_file(
            {
                "id": file_id,
                "user_id": user_id,
                "original_name": stored_name,
                "stored_name": stored_name,
                "file_path": str(dest),
                "mime_type": "audio/wav",
                "file_category": "audio_tts",
                "size_bytes": tts_meta["size_bytes"],
                "sha256": file_id,
                "metadata": {"voice": tts_meta["voice"], "model": tts_meta["model"]},
            }
        )
        return {
            "file_id": record["id"],
            "audio_url": f"/api/files/{record['id']}",
            **tts_meta,
        }
