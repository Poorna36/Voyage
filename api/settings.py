"""
api/settings.py
===============
Runtime settings for the API, read once from environment variables.

Every value has a safe default so the server starts with no configuration
for local development. Production deployments override them through the
environment (Railway, Docker, systemd, ...).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_DEV_ORIGINS = [
    "http://localhost:5173",   # Vite dev server
    "http://127.0.0.1:5173",
    "http://localhost:4173",   # Vite preview
    "http://127.0.0.1:4173",
    "http://localhost:3000",
]


def _env_list(name: str) -> list[str]:
    raw = os.environ.get(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    # Explicit browser origins allowed to call the API. The dev origins are
    # always included; deployments add theirs through CORS_ORIGINS.
    cors_origins: list[str] = field(default_factory=list)
    # Optional regex for preview deployments (e.g. Vercel preview URLs).
    # Never defaults to a catch-all.
    cors_origin_regex: str | None = None
    # Shared secret for endpoints that change server state other than
    # uploads (config writes). When unset, those endpoints are disabled.
    api_key: str | None = None
    # Upload limits.
    max_upload_mb: int = 4096
    max_upload_files: int = 64
    max_zip_uncompressed_mb: int = 8192
    max_zip_members: int = 5000

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_zip_uncompressed_bytes(self) -> int:
        return self.max_zip_uncompressed_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    origins = list(_DEV_ORIGINS)
    for origin in _env_list("CORS_ORIGINS"):
        if origin not in origins:
            origins.append(origin.rstrip("/"))
    return Settings(
        cors_origins=origins,
        cors_origin_regex=os.environ.get("CORS_ORIGIN_REGEX", "").strip() or None,
        api_key=os.environ.get("VOYAGE_API_KEY", "").strip() or None,
        max_upload_mb=_env_int("VOYAGE_MAX_UPLOAD_MB", 4096),
        max_upload_files=_env_int("VOYAGE_MAX_UPLOAD_FILES", 64),
        max_zip_uncompressed_mb=_env_int("VOYAGE_MAX_ZIP_UNCOMPRESSED_MB", 8192),
        max_zip_members=_env_int("VOYAGE_MAX_ZIP_MEMBERS", 5000),
    )
