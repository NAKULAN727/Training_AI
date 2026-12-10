"""Hugging Face API authentication and token verification utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from config import PLACEHOLDER_KEYS


@dataclass
class AuthResult:
    """Structured result of authenticating a Hugging Face API key."""

    is_valid: bool
    status_label: str
    message: str
    username: Optional[str] = None
    fullname: Optional[str] = None
    account_type: Optional[str] = None
    token_role: Optional[str] = None
    masked_key: str = ""


def mask_api_key(api_key: str) -> str:
    """Return a safely masked preview of an API token for UI display."""
    cleaned = api_key.strip()
    if len(cleaned) <= 10:
        return "*" * len(cleaned)
    return f"{cleaned[:6]}...{cleaned[-4:]}"


def verify_hf_api_key(api_key: str) -> AuthResult:
    """Validate format and authenticate the API key via Hugging Face `whoami`."""
    cleaned = (api_key or "").strip()

    if cleaned in PLACEHOLDER_KEYS:
        return AuthResult(
            is_valid=False,
            status_label="Missing API Key",
            message=(
                "No valid Hugging Face API key found. Add HF_API_KEY to the "
                "global .env file or enter a session key in the sidebar."
            ),
        )

    if not cleaned.startswith("hf_"):
        return AuthResult(
            is_valid=False,
            status_label="Invalid Format",
            message="Hugging Face access tokens normally start with 'hf_'.",
            masked_key=mask_api_key(cleaned),
        )

    try:
        api = HfApi(token=cleaned)
        identity = api.whoami()
        auth_meta = identity.get("auth", {}) or {}
        access_token = auth_meta.get("accessToken", {}) or {}

        return AuthResult(
            is_valid=True,
            status_label="Authenticated",
            message="API key verified successfully against Hugging Face.",
            username=identity.get("name"),
            fullname=identity.get("fullname") or identity.get("name"),
            account_type=identity.get("type", "user"),
            token_role=access_token.get("role") or auth_meta.get("type", "token"),
            masked_key=mask_api_key(cleaned),
        )
    except HfHubHTTPError as exc:
        status_code = getattr(exc.response, "status_code", None)
        if status_code in (401, 403):
            detail = "Authentication failed (401/403). Check that your token is active."
        else:
            detail = f"Hugging Face API error ({status_code}): {exc}"
        return AuthResult(
            is_valid=False,
            status_label="Auth Rejected",
            message=detail,
            masked_key=mask_api_key(cleaned),
        )
    except Exception as exc:  # noqa: BLE001 - surface clear network/SDK failure
        return AuthResult(
            is_valid=False,
            status_label="Connection Error",
            message=f"Could not reach Hugging Face authentication endpoint: {exc}",
            masked_key=mask_api_key(cleaned),
        )
