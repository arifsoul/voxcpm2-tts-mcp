"""FastAPI application factory, lifecycle hooks, middleware, and error handlers for VoxCPM2."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import health, keys, tts, voices
from app.config import Settings, get_settings
from app.core.model_manager import ModelManager
from app.core.rate_limit import TokenBucketRateLimiter
from app.core.voice_store import VoiceStore
from app.logging_config import configure_logging
from app.security.auth import APIKeyStore

logger = logging.getLogger(__name__)


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    settings.ensure_directories()
    settings.apply_hf_env()
    configure_logging(level=settings.log_level, fmt=settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s v%s (env=%s, backend=%s, model=%s, models_dir=%s)",
            settings.app_name,
            __version__,
            settings.env,
            settings.engine_backend,
            settings.model_id,
            settings.models_dir,
        )
        key_store = APIKeyStore(
            secrets_dir=settings.resolved_secrets_dir,
            env_client_key=settings.api_key,
            env_admin_key=settings.admin_api_key,
        )
        creds = key_store.ensure_bootstrap_keys()
        if creds.get("api_key"):
            logger.info("Bootstrap credentials ready in %s", key_store.bootstrap_file)

        voice_store = VoiceStore(settings.resolved_voices_dir)
        model_manager = ModelManager(settings=settings, voice_store=voice_store)
        rate_limiter = TokenBucketRateLimiter(
            default_rpm=settings.rate_limit_rpm,
            default_burst=settings.rate_limit_burst,
        )

        app.state.settings = settings
        app.state.key_store = key_store
        app.state.voice_store = voice_store
        app.state.model_manager = model_manager
        app.state.rate_limiter = rate_limiter

        await model_manager.preload_configured_model()
        logger.info(
            "Runtime ready | device=%s | loaded=%s | voices=%d | models_dir=%s",
            model_manager.resolved_device,
            model_manager.loaded_models,
            len(voice_store.list_all()),
            settings.models_dir,
        )
        yield
        logger.info("Shutting down %s; releasing VoxCPM2 model...", settings.app_name)
        model_manager.unload_all()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Production-ready **VoxCPM2** (`openbmb/VoxCPM2`) HTTP API & MCP Runtime:\n"
            "- **30-Language Multilingual TTS** (48kHz native studio-quality output, no language tag required)\n"
            "- **Voice Design**: create any voice from a natural-language `control` description\n"
            "- **Controllable Voice Cloning**: isolated reference cloning without transcripts, with optional `control` style steering\n"
            "- **Ultimate Cloning**: audio continuation with reference audio + `prompt_text` transcript\n"
            "- **Persistent Voice Profiles** (`/v1/voices`) with in-memory `prompt_cache` reuse\n"
            "- **OpenAI-compatible `/v1/audio/speech`**"
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "X-TTS-Model",
            "X-TTS-Model-Repo",
            "X-TTS-Mode",
            "X-TTS-Voice",
            "X-TTS-Sample-Rate",
            "X-TTS-Chunks",
            "X-TTS-Latency-Ms",
            "X-TTS-CFG-Value",
            "X-TTS-Timesteps",
            "X-TTS-Seed",
            "X-TTS-Control",
            "X-RateLimit-Remaining",
        ],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled error for %s %s: %s", request.method, request.url.path, exc)
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "%s %s -> %d (%.1f ms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            req_id,
        )
        return response

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "service": settings.app_name,
            "version": __version__,
            "model_id": settings.model_id,
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "openai_speech": "/v1/audio/speech",
                "unified_tts": "/v1/tts/synthesize",
                "voice_design": "/v1/tts/voice-design",
                "voice_clone_json": "/v1/tts/voice-clone",
                "voice_clone_upload": "/v1/tts/voice-clone/upload",
                "voices_crud": "/v1/voices",
                "models": "/v1/models",
                "speakers": "/v1/speakers",
            },
        }

    app.include_router(health.router)
    app.include_router(tts.router)
    app.include_router(voices.router)
    app.include_router(keys.router)

    return app


app = create_app()
