"""Pydantic v2 request and response schemas for the VoxCPM2-TTS API."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

AudioFormat = Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"]
AudioProfile = Literal["warm", "balanced", "raw"]
CloningMode = Literal["auto", "reference", "continuation", "ultimate"]


class SynthesizeRequest(BaseModel):
    """Unified VoxCPM2 synthesis request (TTS, Voice Design, or registered Voice Cloning)."""

    text: str = Field(..., min_length=1, description="Text to synthesize in any of VoxCPM2's 30 languages.")
    voice: Optional[str] = Field(
        default=None,
        description="Optional registered voice_id/name (e.g. 'bram', 'cahaya') or built-in alias ('default', 'alloy', 'nova', ...).",
    )
    speaker: Optional[str] = Field(
        default=None,
        description="Compatibility alias for `voice`.",
    )
    control: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional VoxCPM2 natural-language Voice Design or Controllable Cloning style instruction (formatted as `(control)text`).",
    )
    prompt_text: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional exact transcript of reference audio to enable Ultimate/Continuation Cloning.",
    )
    cloning_mode: CloningMode = Field(
        default="auto",
        description="'auto' (ultimate if prompt_text & no control, else isolated reference), 'reference', 'continuation', or 'ultimate'.",
    )
    cfg_value: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=10.0,
        description="VoxCPM2 Classifier-Free Guidance scale (official default: 2.0; recommended 1.0-3.0).",
    )
    inference_timesteps: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="VoxCPM2 diffusion solver steps (official default: 10; recommended 4-30).",
    )
    min_len: Optional[int] = Field(default=None, ge=1, le=1000)
    max_len: Optional[int] = Field(default=None, ge=10, le=8192)
    normalize: Optional[bool] = Field(
        default=None,
        description="VoxCPM2 built-in text normalizer toggle (official default: False).",
    )
    denoise: Optional[bool] = Field(
        default=None,
        description="Denoise reference audio if denoiser is enabled on server (official default: False).",
    )
    retry_badcase: Optional[bool] = Field(
        default=None,
        description="Retry automatically on badcase audio/text length ratio (official default: True).",
    )
    retry_badcase_max_times: Optional[int] = Field(default=None, ge=1, le=10)
    retry_badcase_ratio_threshold: Optional[float] = Field(default=None, ge=1.0, le=20.0)
    seed: Optional[int] = Field(
        default=None,
        description="Optional integer random seed for reproducible synthesis.",
    )
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    audio_profile: Optional[AudioProfile] = Field(
        default=None,
        description="Output frequency/loudness mastering profile: 'warm' (default, adem & non-fatiguing), 'balanced', or 'raw'.",
    )

    @property
    def resolved_voice(self) -> Optional[str]:
        return self.voice or self.speaker


class VoiceDesignRequest(BaseModel):
    """Dedicated VoxCPM2 Voice Design request (create a voice purely from a text description)."""

    text: str = Field(..., min_length=1, description="Text to synthesize.")
    control: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Natural-language voice description (gender, age, tone, emotion, pace, e.g. 'A young woman, gentle and sweet voice').",
    )
    cfg_value: Optional[float] = Field(default=None, ge=0.1, le=10.0)
    inference_timesteps: Optional[int] = Field(default=None, ge=1, le=100)
    min_len: Optional[int] = Field(default=None, ge=1, le=1000)
    max_len: Optional[int] = Field(default=None, ge=10, le=8192)
    normalize: Optional[bool] = Field(default=None)
    retry_badcase: Optional[bool] = Field(default=None)
    retry_badcase_max_times: Optional[int] = Field(default=None, ge=1, le=10)
    retry_badcase_ratio_threshold: Optional[float] = Field(default=None, ge=1.0, le=20.0)
    seed: Optional[int] = Field(default=None)
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    audio_profile: Optional[AudioProfile] = Field(
        default=None,
        description="Output frequency/loudness mastering profile: 'warm' (default, adem & non-fatiguing), 'balanced', or 'raw'.",
    )


class VoiceCloneJSONRequest(BaseModel):
    """VoxCPM2 Controllable Cloning (reference only) or Ultimate Cloning (reference + prompt_text)."""

    text: str = Field(..., min_length=1, description="Target text to speak in the cloned voice.")
    voice_id: Optional[str] = Field(
        default=None,
        description="ID or name of a previously registered voice profile from POST /v1/voices (e.g. 'bram', 'cahaya').",
    )
    ref_audio_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded reference audio (WAV/MP3/OGG/FLAC/M4A; 5-15s clean speech recommended).",
    )
    ref_audio_url: Optional[str] = Field(
        default=None,
        description="Public HTTP(S) URL to a reference audio clip.",
    )
    control: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional style/emotion instruction for Controllable Voice Cloning (e.g. 'slightly faster, cheerful tone').",
    )
    prompt_text: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional exact transcript of reference audio for Ultimate/Continuation Cloning.",
    )
    cloning_mode: CloningMode = Field(default="auto")
    cfg_value: Optional[float] = Field(default=None, ge=0.1, le=10.0)
    inference_timesteps: Optional[int] = Field(default=None, ge=1, le=100)
    min_len: Optional[int] = Field(default=None, ge=1, le=1000)
    max_len: Optional[int] = Field(default=None, ge=10, le=8192)
    normalize: Optional[bool] = Field(default=None)
    denoise: Optional[bool] = Field(default=None)
    retry_badcase: Optional[bool] = Field(default=None)
    retry_badcase_max_times: Optional[int] = Field(default=None, ge=1, le=10)
    retry_badcase_ratio_threshold: Optional[float] = Field(default=None, ge=1.0, le=20.0)
    seed: Optional[int] = Field(default=None)
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    audio_profile: Optional[AudioProfile] = Field(
        default=None,
        description="Output frequency/loudness mastering profile: 'warm' (default, adem & non-fatiguing), 'balanced', or 'raw'.",
    )

    @model_validator(mode="after")
    def _validate_reference_source(self) -> "VoiceCloneJSONRequest":
        sources = [
            bool(self.voice_id),
            bool(self.ref_audio_base64),
            bool(self.ref_audio_url),
        ]
        if sum(sources) != 1:
            raise ValueError(
                "Provide exactly one of 'voice_id', 'ref_audio_base64', or 'ref_audio_url'."
            )
        return self


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible /v1/audio/speech request payload."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(
        default="voxcpm2",
        description="Supports 'voxcpm2', 'openbmb/VoxCPM2', 'tts-1', 'tts-1-hd', or 'auto'.",
    )
    input: str = Field(..., min_length=1, description="Text to synthesize.")
    voice: str = Field(
        default="default",
        description="Built-in voice ('default'), OpenAI alias (alloy/nova/shimmer/echo/onyx/fable), or any registered voice_id/name.",
    )
    response_format: AudioFormat = Field(default="mp3")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    instructions: Optional[str] = Field(
        default=None,
        max_length=500,
        description="OpenAI TTS instructions alias mapped directly to VoxCPM2 `control`.",
    )
    control: Optional[str] = Field(default=None, max_length=500)
    prompt_text: Optional[str] = Field(default=None, max_length=2000)
    cloning_mode: CloningMode = Field(default="auto")
    cfg_value: Optional[float] = Field(default=None, ge=0.1, le=10.0)
    inference_timesteps: Optional[int] = Field(default=None, ge=1, le=100)
    seed: Optional[int] = Field(default=None)
    audio_profile: Optional[AudioProfile] = Field(
        default=None,
        description="Output frequency/loudness mastering profile: 'warm' (default, adem & non-fatiguing), 'balanced', or 'raw'.",
    )

    @property
    def resolved_control(self) -> Optional[str]:
        return self.control or self.instructions


class VoiceProfileResponse(BaseModel):
    voice_id: str
    name: str
    description: Optional[str] = None
    language: str = "id"
    prompt_text: Optional[str] = None
    default_cfg_value: float = 2.0
    default_inference_timesteps: int = 10
    default_control: Optional[str] = None
    duration_seconds: float
    sample_rate: int
    created_at: str
    match_score: Optional[float] = None
    matched_traits: Optional[List[str]] = None


class VoiceListResponse(BaseModel):
    voices: List[VoiceProfileResponse]
    total: int
    query: Optional[str] = None


class CreateVoiceJSONRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Voice character description (gender, age, tone, speaking style).",
    )
    language: str = Field(default="id")
    prompt_text: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional exact transcript of the reference clip (enables VoxCPM2 Ultimate Cloning).",
    )
    default_cfg_value: float = Field(default=2.0, ge=0.1, le=10.0)
    default_inference_timesteps: int = Field(default=10, ge=1, le=100)
    default_control: Optional[str] = Field(default=None, max_length=500)
    auto_describe: bool = Field(
        default=True,
        description="Auto-generate an acoustic timbre character description if `description` is omitted.",
    )
    ref_audio_base64: Optional[str] = Field(default=None)
    ref_audio_url: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def _validate_source(self) -> "CreateVoiceJSONRequest":
        if bool(self.ref_audio_base64) == bool(self.ref_audio_url):
            raise ValueError("Provide exactly one of 'ref_audio_base64' or 'ref_audio_url'.")
        return self


class UpdateVoiceRequest(BaseModel):
    """Update a registered voice profile's metadata or VoxCPM2 defaults."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    description: Optional[str] = Field(default=None, max_length=500)
    language: Optional[str] = Field(default=None, min_length=1, max_length=50)
    prompt_text: Optional[str] = Field(default=None, max_length=2000)
    default_cfg_value: Optional[float] = Field(default=None, ge=0.1, le=10.0)
    default_inference_timesteps: Optional[int] = Field(default=None, ge=1, le=100)
    default_control: Optional[str] = Field(default=None, max_length=500)


class APIKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    role: Literal["client", "admin"] = Field(default="client")
    rate_limit_rpm: Optional[int] = Field(default=None, ge=1, le=10000)


class APIKeyRecordPublic(BaseModel):
    key_id: str
    name: str
    role: Literal["client", "admin"]
    prefix: str
    created_at: str
    revoked: bool = False
    rate_limit_rpm: Optional[int] = None


class APIKeyCreateResponse(APIKeyRecordPublic):
    api_key: str = Field(..., description="Plaintext API key (shown only once at creation).")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    backend: str
    model_id: str
    device: str
    optimize: bool
    cuda_available: bool
    gpu_name: Optional[str] = None
    vram_allocated_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    models_dir: str
    loaded_models: List[str]
    registered_voices: int
    active_inferences: int
    queued_inferences: int
