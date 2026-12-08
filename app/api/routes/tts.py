"""VoxCPM2 TTS synthesis endpoints: Unified TTS, Voice Design, Voice Cloning (JSON/Upload), and OpenAI-compatible."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response

from app.api.deps import get_app_settings, get_model_manager, require_api_key
from app.config import Settings
from app.core.audio import (
    AudioProcessingError,
    decode_base64_audio,
    encode_audio,
    fetch_url_audio,
    load_and_normalize_reference_audio,
)
from app.core.model_manager import (
    InferenceTimeoutError,
    ModelManager,
    QueueFullError,
    SynthesisResult,
)
from app.schemas import (
    AudioFormat,
    AudioProfile,
    CloningMode,
    OpenAISpeechRequest,
    SynthesizeRequest,
    VoiceCloneJSONRequest,
    VoiceDesignRequest,
)

router = APIRouter(tags=["Text-to-Speech"], dependencies=[Depends(require_api_key)])


def _validate_text_length(text: str, settings: Settings) -> None:
    if len(text) > settings.max_text_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Text exceeds maximum allowed length of {settings.max_text_length} characters.",
        )


def _build_audio_response(
    request: Request,
    result: SynthesisResult,
    fmt: str,
) -> Response:
    audio_bytes, mime = encode_audio(result.wav, result.sample_rate, fmt=fmt)
    headers = {
        "Content-Disposition": f'inline; filename="speech.{fmt}"',
        "X-TTS-Model": "voxcpm2",
        "X-TTS-Model-Repo": result.model_id,
        "X-TTS-Mode": result.mode,
        "X-TTS-Voice": result.voice_label,
        "X-TTS-Sample-Rate": str(result.sample_rate),
        "X-TTS-Chunks": str(result.chunks_count),
        "X-TTS-Latency-Ms": str(result.elapsed_ms),
        "X-TTS-CFG-Value": str(result.cfg_value),
        "X-TTS-Timesteps": str(result.inference_timesteps),
        "X-TTS-Audio-Profile": result.audio_profile,
    }
    if result.seed is not None:
        headers["X-TTS-Seed"] = str(result.seed)
    if result.control:
        headers["X-TTS-Control"] = result.control
    remaining = getattr(request.state, "rate_limit_remaining", None)
    if remaining is not None:
        headers["X-RateLimit-Remaining"] = str(remaining)
    return Response(content=audio_bytes, media_type=mime, headers=headers)


def _map_inference_error(exc: Exception) -> HTTPException:
    if isinstance(exc, AudioProcessingError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, QueueFullError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": "5"},
        )
    if isinstance(exc, InferenceTimeoutError):
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"VoxCPM2 synthesis failed: {exc}",
    )


@router.post("/v1/tts/synthesize", summary="Unified VoxCPM2 synthesis (TTS, Voice Design, or Registered Voice Cloning)")
async def synthesize_unified(
    request: Request,
    payload: SynthesizeRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    try:
        result = await manager.synthesize(
            text=payload.text,
            voice=payload.resolved_voice,
            control=payload.control,
            prompt_text=payload.prompt_text,
            cloning_mode=payload.cloning_mode,
            cfg_value=payload.cfg_value,
            inference_timesteps=payload.inference_timesteps,
            min_len=payload.min_len,
            max_len=payload.max_len,
            normalize=payload.normalize,
            denoise=payload.denoise,
            retry_badcase=payload.retry_badcase,
            retry_badcase_max_times=payload.retry_badcase_max_times,
            retry_badcase_ratio_threshold=payload.retry_badcase_ratio_threshold,
            seed=payload.seed,
            speed=payload.speed,
            audio_profile=payload.audio_profile,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post("/v1/tts/voice-design", summary="VoxCPM2 Voice Design (create a voice purely from a natural-language description)")
async def synthesize_voice_design(
    request: Request,
    payload: VoiceDesignRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    try:
        result = await manager.synthesize(
            text=payload.text,
            voice=None,
            control=payload.control,
            cfg_value=payload.cfg_value,
            inference_timesteps=payload.inference_timesteps,
            min_len=payload.min_len,
            max_len=payload.max_len,
            normalize=payload.normalize,
            retry_badcase=payload.retry_badcase,
            retry_badcase_max_times=payload.retry_badcase_max_times,
            retry_badcase_ratio_threshold=payload.retry_badcase_ratio_threshold,
            seed=payload.seed,
            speed=payload.speed,
            audio_profile=payload.audio_profile,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/voice-clone",
    summary="VoxCPM2 Controllable or Ultimate Voice Cloning (profile voice_id, base64, or URL)",
)
async def synthesize_voice_clone_json(
    request: Request,
    payload: VoiceCloneJSONRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024

    try:
        if payload.voice_id:
            result = await manager.synthesize(
                text=payload.text,
                voice=payload.voice_id,
                control=payload.control,
                prompt_text=payload.prompt_text,
                cloning_mode=payload.cloning_mode,
                cfg_value=payload.cfg_value,
                inference_timesteps=payload.inference_timesteps,
                min_len=payload.min_len,
                max_len=payload.max_len,
                normalize=payload.normalize,
                denoise=payload.denoise,
                retry_badcase=payload.retry_badcase,
                retry_badcase_max_times=payload.retry_badcase_max_times,
                retry_badcase_ratio_threshold=payload.retry_badcase_ratio_threshold,
                seed=payload.seed,
                speed=payload.speed,
                audio_profile=payload.audio_profile,
            )
            return _build_audio_response(request, result, payload.response_format)

        if payload.ref_audio_base64:
            raw_bytes = decode_base64_audio(payload.ref_audio_base64, max_bytes=max_bytes)
        else:
            assert payload.ref_audio_url is not None
            raw_bytes = await fetch_url_audio(payload.ref_audio_url, max_bytes=max_bytes)

        ref_wav, ref_sr, _ = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
        result = await manager.synthesize(
            text=payload.text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            control=payload.control,
            prompt_text=payload.prompt_text,
            cloning_mode=payload.cloning_mode,
            cfg_value=payload.cfg_value,
            inference_timesteps=payload.inference_timesteps,
            min_len=payload.min_len,
            max_len=payload.max_len,
            normalize=payload.normalize,
            denoise=payload.denoise,
            retry_badcase=payload.retry_badcase,
            retry_badcase_max_times=payload.retry_badcase_max_times,
            retry_badcase_ratio_threshold=payload.retry_badcase_ratio_threshold,
            seed=payload.seed,
            speed=payload.speed,
            audio_profile=payload.audio_profile,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/voice-clone/upload",
    summary="One-shot VoxCPM2 Voice Cloning via multipart audio upload (no transcript required; optional prompt_text/control)",
)
async def synthesize_voice_clone_upload(
    request: Request,
    text: str = Form(..., min_length=1),
    ref_audio: UploadFile = File(
        ..., description="Reference audio clip (WAV/MP3/OGG/FLAC/M4A; 5-15s clean speech recommended)."
    ),
    control: Optional[str] = Form(default=None),
    prompt_text: Optional[str] = Form(default=None),
    cloning_mode: CloningMode = Form(default="auto"),
    cfg_value: Optional[float] = Form(default=None, ge=0.1, le=10.0),
    inference_timesteps: Optional[int] = Form(default=None, ge=1, le=100),
    min_len: Optional[int] = Form(default=None, ge=1, le=1000),
    max_len: Optional[int] = Form(default=None, ge=10, le=8192),
    normalize: Optional[bool] = Form(default=None),
    denoise: Optional[bool] = Form(default=None),
    retry_badcase: Optional[bool] = Form(default=None),
    seed: Optional[int] = Form(default=None),
    response_format: AudioFormat = Form(default="wav"),
    speed: float = Form(default=1.0, ge=0.5, le=2.0),
    audio_profile: Optional[AudioProfile] = Form(default=None),
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(text, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await ref_audio.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded audio exceeds maximum limit of {settings.max_upload_mb} MB.",
        )

    try:
        ref_wav, ref_sr, _ = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
        result = await manager.synthesize(
            text=text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            control=control,
            prompt_text=prompt_text,
            cloning_mode=cloning_mode,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            min_len=min_len,
            max_len=max_len,
            normalize=normalize,
            denoise=denoise,
            retry_badcase=retry_badcase,
            seed=seed,
            speed=speed,
            audio_profile=audio_profile,
        )
        return _build_audio_response(request, result, response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post("/v1/audio/speech", summary="OpenAI-compatible TTS endpoint backed by VoxCPM2")
async def openai_audio_speech(
    request: Request,
    payload: OpenAISpeechRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.input, settings)
    try:
        result = await manager.synthesize(
            text=payload.input,
            voice=payload.voice,
            control=payload.resolved_control,
            prompt_text=payload.prompt_text,
            cloning_mode=payload.cloning_mode,
            cfg_value=payload.cfg_value,
            inference_timesteps=payload.inference_timesteps,
            seed=payload.seed,
            speed=payload.speed,
            audio_profile=payload.audio_profile,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc
