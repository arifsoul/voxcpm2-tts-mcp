"""Model Manager for OpenBMB/VoxCPM2 with Drive-persistent weights, prompt caching, and concurrency safety."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import inspect
import logging
import os
import random
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import anyio
import numpy as np
import soundfile as sf
import torch

from app.config import Settings
from app.core.audio import adjust_speed, master_speech_audio, stitch_audio_chunks
from app.core.text_chunker import split_text_chunks
from app.core.text_normalizer import normalize_text_for_voxcpm2
from app.core.voice_store import VoiceProfile, VoiceStore

logger = logging.getLogger(__name__)

# Official openbmb/VoxCPM2 repository files stored flat on Google Drive (Drive FUSE safe)
VOXCPM2_MODEL_FILES: Tuple[Tuple[str, int], ...] = (
    ("config.json", 100),
    ("tokenizer.json", 100_000),
    ("tokenizer_config.json", 50),
    ("special_tokens_map.json", 2),
    ("tokenization_voxcpm2.py", 50),
    ("audiovae.pth", 10_000_000),
    ("model.safetensors", 100_000_000),
)

# All 30 officially supported VoxCPM2 languages (no language tag needed)
SUPPORTED_LANGUAGES: Tuple[str, ...] = (
    "Arabic",
    "Burmese",
    "Chinese",
    "Danish",
    "Dutch",
    "English",
    "Finnish",
    "French",
    "German",
    "Greek",
    "Hebrew",
    "Hindi",
    "Indonesian",
    "Italian",
    "Japanese",
    "Khmer",
    "Korean",
    "Lao",
    "Malay",
    "Norwegian",
    "Polish",
    "Portuguese",
    "Russian",
    "Spanish",
    "Swahili",
    "Swedish",
    "Tagalog",
    "Thai",
    "Turkish",
    "Vietnamese",
)

# Built-in default voice / OpenAI drop-in aliases mapped cleanly to native VoxCPM2 Voice Design controls
BUILTIN_SPEAKERS: Dict[str, Dict[str, str]] = {
    "default": {
        "mode": "tts",
        "control": "",
        "description": "Default VoxCPM2 context-aware speaker (no control prompt).",
    },
    "alloy": {
        "mode": "voice_design",
        "control": "Balanced, clear, natural adult voice",
        "description": "OpenAI alias -> balanced clear VoxCPM2 voice design.",
    },
    "nova": {
        "mode": "voice_design",
        "control": "Warm, friendly, bright young female voice",
        "description": "OpenAI alias -> warm female VoxCPM2 voice design.",
    },
    "shimmer": {
        "mode": "voice_design",
        "control": "Soft, gentle, soothing female voice",
        "description": "OpenAI alias -> soft gentle female VoxCPM2 voice design.",
    },
    "echo": {
        "mode": "voice_design",
        "control": "Clear, calm, resonant adult male voice",
        "description": "OpenAI alias -> calm male VoxCPM2 voice design.",
    },
    "onyx": {
        "mode": "voice_design",
        "control": "Deep, authoritative, warm low-pitched male voice",
        "description": "OpenAI alias -> deep male VoxCPM2 voice design.",
    },
    "fable": {
        "mode": "voice_design",
        "control": "Expressive, engaging storyteller voice",
        "description": "OpenAI alias -> expressive storyteller VoxCPM2 voice design.",
    },
}

CloningMode = Literal["auto", "reference", "continuation", "ultimate"]


class QueueFullError(RuntimeError):
    """Raised when the inference queue has reached capacity."""


class InferenceTimeoutError(TimeoutError):
    """Raised when inference exceeds configured timeout."""


@dataclass
class SynthesisResult:
    wav: np.ndarray
    sample_rate: int
    model_id: str
    mode: str
    voice_label: str
    chunks_count: int
    elapsed_ms: float
    cfg_value: float
    inference_timesteps: int
    seed: Optional[int] = None
    control: Optional[str] = None
    audio_profile: str = "warm"


def _ensure_hf_file_flat(
    repo_id: str,
    filename: str,
    local_dir: Path,
    *,
    token: Optional[str] = None,
    min_bytes: int = 2,
) -> Path:
    """
    Download a single file directly into `local_dir` as a real flat file (no symlinks),
    which avoids Google Drive FUSE symlink corruption and avoids re-downloading across restarts.
    """
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    local_dir.mkdir(parents=True, exist_ok=True)
    target = local_dir / filename

    if target.exists() and not target.is_symlink() and target.stat().st_size >= min_bytes:
        return target

    if target.is_symlink() or (target.exists() and target.stat().st_size < min_bytes):
        try:
            target.unlink()
        except OSError:
            pass

    logger.info("Downloading %s/%s -> %s", repo_id, filename, target)
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
        token=token or os.environ.get("HF_TOKEN") or None,
    )
    if not target.exists() or target.stat().st_size < min_bytes:
        raise RuntimeError(
            f"Downloaded file {target} appears corrupt or truncated "
            f"(size={target.stat().st_size if target.exists() else 0} bytes)."
        )
    return target


def ensure_voxcpm2_weights(
    model_id: str,
    model_dir: Path,
    *,
    token: Optional[str] = None,
) -> Path:
    """Ensure all required openbmb/VoxCPM2 weights exist as real flat files in `model_dir`."""
    if os.path.isdir(model_id):
        return Path(model_id)

    for filename, min_bytes in VOXCPM2_MODEL_FILES:
        _ensure_hf_file_flat(
            model_id,
            filename,
            model_dir,
            token=token,
            min_bytes=min_bytes,
        )
    return model_dir


def format_voxcpm2_text(text: str, control: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """
    Format text using official VoxCPM2 convention: `({control}){text}`.
    Strips parentheses inside `control` so the `(control)text` syntax stays valid
    (matching OpenBMB/VoxCPM `app.py` and `cli.py`).
    """
    clean_text = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()
    if not clean_text:
        raise ValueError("Text must be a non-empty string.")

    clean_ctrl = (control or "").strip()
    if clean_ctrl:
        clean_ctrl = re.sub(r"[()（）]", "", clean_ctrl).strip()
    if clean_ctrl:
        return f"({clean_ctrl}){clean_text}", clean_ctrl
    return clean_text, None


class _MockVoxCPM2TTSInner:
    """Deterministic lightweight mock for CI/unit testing without downloading 4.7GB weights."""

    def __init__(self) -> None:
        self.sample_rate = 48000
        self.last_successful_seed: Optional[int] = None

    def build_prompt_cache(
        self,
        prompt_text: Optional[str] = None,
        prompt_wav_path: Optional[str] = None,
        reference_wav_path: Optional[str] = None,
        trim_silence_vad: bool = False,
    ) -> Dict[str, Any]:
        if (prompt_wav_path is None) != (prompt_text is None):
            raise ValueError("prompt_wav_path and prompt_text must both be provided or both be None")
        if prompt_wav_path is None and reference_wav_path is None:
            raise ValueError("At least one of prompt_wav_path or reference_wav_path must be provided")
        cache: Dict[str, Any] = {}
        if reference_wav_path:
            cache["ref_audio_feat"] = str(reference_wav_path)
        if prompt_wav_path and prompt_text is not None:
            cache["prompt_text"] = prompt_text
            cache["audio_feat"] = str(prompt_wav_path)
        if "ref_audio_feat" in cache and "audio_feat" in cache:
            cache["mode"] = "ref_continuation"
        elif "ref_audio_feat" in cache:
            cache["mode"] = "reference"
        else:
            cache["mode"] = "continuation"
        return cache

    def generate_with_prompt_cache(
        self,
        target_text: str,
        prompt_cache: Optional[Dict[str, Any]] = None,
        min_len: int = 2,
        max_len: int = 4096,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
        retry_badcase: bool = True,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del min_len, max_len, inference_timesteps, cfg_value, retry_badcase
        del retry_badcase_max_times, retry_badcase_ratio_threshold
        resolved_seed = int(seed) if seed is not None else 42
        self.last_successful_seed = resolved_seed
        h = hashlib.sha256(f"{target_text}|{prompt_cache}|{resolved_seed}".encode("utf-8")).digest()
        freq = 180.0 + (h[0] / 255.0) * 160.0
        duration = min(max(0.45, len(target_text) * 0.025), 3.0)
        n = int(self.sample_rate * duration)
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
        env = np.minimum(1.0, np.minimum(t * 25.0, (duration - t) * 25.0)).astype(np.float32)
        wav = (0.25 * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        tensor = torch.from_numpy(wav).unsqueeze(0)
        return tensor, torch.zeros(1, dtype=torch.long), torch.zeros(1, 1, 1)


class _MockVoxCPM2Pipeline:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.tts_model = _MockVoxCPM2TTSInner()
        self.denoiser = None
        self.text_normalizer = None


class ModelManager:
    """
    Thread- & async-safe runtime manager for `openbmb/VoxCPM2`:
      - Persistent flat-file Drive storage (`models/voxcpm2/`)
      - Official VoxCPM2 defaults (`cfg_value=2.0`, `inference_timesteps=10`, 48kHz output)
      - All 3 native VoxCPM2 modes: TTS/Voice Design, Controllable Cloning, Ultimate Cloning
      - Cached `prompt_cache` per registered `voice_id`
      - Concurrency semaphore, queue cap, and inference timeout
    """

    def __init__(self, settings: Settings, voice_store: VoiceStore) -> None:
        self.settings = settings
        self.voice_store = voice_store

        self._model: Optional[Any] = None
        self._load_lock = threading.RLock()
        self._infer_lock = threading.Lock()

        self._semaphore = asyncio.Semaphore(settings.max_concurrent_inference)
        self._state_lock = asyncio.Lock()
        self.active_inferences: int = 0
        self.queued_inferences: int = 0

        self.resolved_device = self._detect_device()
        self.resolved_optimize = self._resolve_optimize()
        settings.apply_hf_env()

    def _detect_device(self) -> str:
        req = self.settings.device.strip().lower()
        cuda_ok = torch.cuda.is_available()
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if req == "auto":
            if cuda_ok:
                return "cuda"
            if mps_ok:
                return "mps"
            return "cpu"
        if req.startswith("cuda") and not cuda_ok:
            logger.warning("CUDA requested (%s) but not available; falling back to CPU.", req)
            return "cpu"
        if req == "mps" and not mps_ok:
            logger.warning("MPS requested but not available; falling back to CPU.")
            return "cpu"
        return req

    def _resolve_optimize(self) -> bool:
        opt = self.settings.optimize.strip().lower()
        if opt == "true":
            return self.resolved_device.startswith("cuda")
        if opt == "false":
            return False
        # "auto": enable torch.compile on CUDA GPUs with native bfloat16 (Ampere+, sm_80+);
        # Turing/T4 (sm_75) skips bf16 inductor compilation and wastes several minutes in warmup.
        if not self.resolved_device.startswith("cuda") or not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 8

    @property
    def is_loaded(self) -> bool:
        with self._load_lock:
            return self._model is not None

    @property
    def loaded_models(self) -> List[str]:
        return ["voxcpm2"] if self.is_loaded else []

    def get_hardware_status(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        info: Dict[str, Any] = {
            "backend": self.settings.engine_backend,
            "device": self.resolved_device,
            "optimize": self.resolved_optimize,
            "cuda_available": cuda_ok,
            "gpu_name": None,
            "vram_allocated_mb": None,
            "vram_total_mb": None,
            "models_dir": str(self.settings.models_dir),
            "model_dir": str(self.settings.resolved_model_dir),
        }
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024**2), 1)
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        return info

    def get_catalog(self) -> Dict[str, Any]:
        return {
            "models": [
                {
                    "id": "voxcpm2",
                    "huggingface_repo": self.settings.model_id,
                    "sample_rate": 48000,
                    "languages_count": len(SUPPORTED_LANGUAGES),
                    "capabilities": [
                        "text-to-speech",
                        "voice-design",
                        "controllable-voice-cloning",
                        "ultimate-voice-cloning",
                        "multilingual-30-languages",
                        "48khz-output",
                    ],
                    "defaults": {
                        "cfg_value": self.settings.default_cfg_value,
                        "inference_timesteps": self.settings.default_inference_timesteps,
                        "min_len": self.settings.default_min_len,
                        "max_len": self.settings.default_max_len,
                        "normalize": self.settings.default_normalize,
                        "denoise": self.settings.default_denoise,
                        "retry_badcase": self.settings.default_retry_badcase,
                        "retry_badcase_max_times": self.settings.default_retry_badcase_max_times,
                        "retry_badcase_ratio_threshold": self.settings.default_retry_badcase_ratio_threshold,
                        "audio_profile": self.settings.default_audio_profile,
                        "normalize_id_numbers": self.settings.normalize_id_numbers,
                    },
                    "loaded": self.is_loaded,
                }
            ],
            "supported_languages": list(SUPPORTED_LANGUAGES),
        }

    def _load_model_sync(self) -> Any:
        with self._load_lock:
            if self._model is not None:
                return self._model

            if self.settings.engine_backend == "mock":
                logger.info("Loading mock VoxCPM2 backend for testing.")
                self._model = _MockVoxCPM2Pipeline(self.settings.model_id)
                return self._model

            t0 = time.perf_counter()
            model_dir = ensure_voxcpm2_weights(
                self.settings.model_id,
                self.settings.resolved_model_dir,
                token=self.settings.hf_token,
            )
            logger.info(
                "Loading VoxCPM2 from %s (device=%s, optimize=%s, load_denoiser=%s)...",
                model_dir,
                self.resolved_device,
                self.resolved_optimize,
                self.settings.load_denoiser,
            )
            from voxcpm import VoxCPM

            lora_path = (self.settings.lora_weights_path or "").strip() or None
            self._model = VoxCPM(
                voxcpm_model_path=str(model_dir),
                zipenhancer_model_path=(
                    self.settings.zipenhancer_model_id if self.settings.load_denoiser else None
                ),
                enable_denoiser=self.settings.load_denoiser,
                optimize=self.resolved_optimize,
                device=self.resolved_device,
                lora_weights_path=lora_path,
            )
            elapsed = time.perf_counter() - t0
            logger.info(
                "VoxCPM2 ready in %.2fs | sample_rate=%d Hz | device=%s",
                elapsed,
                self._model.tts_model.sample_rate,
                self.resolved_device,
            )
            return self._model

    async def preload_configured_model(self) -> None:
        if not self.settings.preload_model:
            logger.info("TTS_PRELOAD_MODEL=false; VoxCPM2 will lazy-load on first request.")
            return
        await anyio.to_thread.run_sync(self._load_model_sync)

    def unload_all(self) -> None:
        with self._load_lock:
            self._model = None
            self.voice_store.clear_prompt_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    async def _run_queued(self, fn, *args, **kwargs):
        async with self._state_lock:
            if self.queued_inferences >= self.settings.max_queue_size:
                raise QueueFullError(
                    f"Inference queue is full ({self.settings.max_queue_size} pending requests). Retry shortly."
                )
            self.queued_inferences += 1

        try:
            await self._semaphore.acquire()
        except BaseException:
            async with self._state_lock:
                self.queued_inferences = max(0, self.queued_inferences - 1)
            raise

        async with self._state_lock:
            self.queued_inferences = max(0, self.queued_inferences - 1)
            self.active_inferences += 1

        try:
            return await asyncio.wait_for(
                anyio.to_thread.run_sync(lambda: fn(*args, **kwargs)),
                timeout=self.settings.inference_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise InferenceTimeoutError(
                f"VoxCPM2 inference exceeded timeout of {self.settings.inference_timeout_seconds:.0f}s."
            ) from exc
        finally:
            self._semaphore.release()
            async with self._state_lock:
                self.active_inferences = max(0, self.active_inferences - 1)

    def _resolve_cloning_mode(
        self,
        cloning_mode: CloningMode,
        *,
        has_ref_audio: bool,
        prompt_text: Optional[str],
        control: Optional[str],
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Determine effective VoxCPM2 generation mode and validate control/prompt_text rules:
          - If no reference audio -> 'voice_design' (if control) else 'tts'
          - If reference audio:
            - 'reference': Controllable Cloning (isolated reference_wav_path; control allowed!)
            - 'continuation': prompt_wav_path + prompt_text (no control)
            - 'ultimate' / 'ref_continuation': reference_wav_path + prompt_wav_path + prompt_text (no control)
            - 'auto': if prompt_text and NOT control -> 'ref_continuation'; else -> 'reference'
        """
        clean_pt = (prompt_text or "").strip() or None
        clean_ctrl = (control or "").strip() or None

        if not has_ref_audio:
            mode = "voice_design" if clean_ctrl else "tts"
            return mode, None, clean_ctrl

        if cloning_mode == "reference":
            return "reference", None, clean_ctrl

        if cloning_mode in ("continuation", "ultimate"):
            if not clean_pt:
                raise ValueError(
                    f"cloning_mode='{cloning_mode}' requires 'prompt_text' (transcript of the reference audio)."
                )
            if clean_ctrl:
                raise ValueError(
                    "VoxCPM2 does not combine `control` with continuation `prompt_text`. "
                    "Use cloning_mode='reference' (without prompt_text) for controllable voice cloning."
                )
            return ("ref_continuation" if cloning_mode == "ultimate" else "continuation"), clean_pt, None

        # cloning_mode == "auto"
        if clean_pt and not clean_ctrl:
            return "ref_continuation", clean_pt, None
        return "reference", None, clean_ctrl

    def _get_or_build_profile_prompt_cache(
        self,
        model: Any,
        profile: VoiceProfile,
        *,
        effective_mode: str,
        prompt_text: Optional[str],
        denoise: bool,
    ) -> Any:
        # When denoise=True and denoiser is active, run denoiser on a temp copy without polluting cache
        if denoise and getattr(model, "denoiser", None) is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp_path = tmp.name
            try:
                model.denoiser.enhance(profile.audio_path, output_path=tmp_path)
                return self._build_prompt_cache_for_path(
                    model,
                    wav_path=tmp_path,
                    effective_mode=effective_mode,
                    prompt_text=prompt_text,
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        pt_hash = hashlib.sha1((prompt_text or "").encode("utf-8")).hexdigest()[:10]
        cache_key = f"{effective_mode}:{pt_hash}"
        cached = self.voice_store.get_cached_prompt(profile.voice_id, cache_key)
        if cached is not None:
            return cached

        built = self._build_prompt_cache_for_path(
            model,
            wav_path=profile.audio_path,
            effective_mode=effective_mode,
            prompt_text=prompt_text,
        )
        self.voice_store.set_cached_prompt(profile.voice_id, cache_key, built)
        return built

    def _build_prompt_cache_for_path(
        self,
        model: Any,
        *,
        wav_path: str,
        effective_mode: str,
        prompt_text: Optional[str],
    ) -> Any:
        tts_model = model.tts_model
        if effective_mode == "reference":
            return tts_model.build_prompt_cache(reference_wav_path=wav_path)
        if effective_mode == "continuation":
            return tts_model.build_prompt_cache(
                prompt_text=prompt_text,
                prompt_wav_path=wav_path,
            )
        if effective_mode == "ref_continuation":
            return tts_model.build_prompt_cache(
                prompt_text=prompt_text,
                prompt_wav_path=wav_path,
                reference_wav_path=wav_path,
            )
        return None

    def _synthesize_sync(
        self,
        *,
        text: str,
        voice: Optional[str] = None,
        control: Optional[str] = None,
        prompt_text: Optional[str] = None,
        cloning_mode: CloningMode = "auto",
        ref_wav: Optional[np.ndarray] = None,
        ref_sr: Optional[int] = None,
        cfg_value: Optional[float] = None,
        inference_timesteps: Optional[int] = None,
        min_len: Optional[int] = None,
        max_len: Optional[int] = None,
        normalize: Optional[bool] = None,
        denoise: Optional[bool] = None,
        retry_badcase: Optional[bool] = None,
        retry_badcase_max_times: Optional[int] = None,
        retry_badcase_ratio_threshold: Optional[float] = None,
        seed: Optional[int] = None,
        speed: float = 1.0,
        audio_profile: Optional[str] = None,
    ) -> SynthesisResult:
        t0 = time.perf_counter()
        model = self._load_model_sync()
        tts_model = model.tts_model
        sample_rate = int(getattr(tts_model, "sample_rate", 48000))

        # Resolve voice: registered profile vs built-in/OpenAI alias vs one-shot audio
        profile: Optional[VoiceProfile] = None
        voice_label = "default"
        resolved_control = control
        resolved_prompt_text = prompt_text

        if ref_wav is not None:
            voice_label = "oneshot_clone"
        elif voice and voice.strip():
            v_clean = voice.strip()
            profile = self.voice_store.get(v_clean)
            if profile is not None:
                voice_label = profile.name
                if resolved_prompt_text is None and profile.prompt_text:
                    resolved_prompt_text = profile.prompt_text
                if resolved_control is None and profile.default_control:
                    resolved_control = profile.default_control
            elif v_clean.lower() in BUILTIN_SPEAKERS:
                builtin = BUILTIN_SPEAKERS[v_clean.lower()]
                voice_label = v_clean.lower()
                if not resolved_control and builtin.get("control"):
                    resolved_control = builtin["control"]
            else:
                raise KeyError(
                    f"Voice '{voice}' not found. Register it via POST /v1/voices or use one of: "
                    f"{', '.join(BUILTIN_SPEAKERS.keys())}."
                )

        # Resolve VoxCPM2 hyperparameters (explicit -> profile default -> VoxCPM2 official default)
        eff_cfg = (
            float(cfg_value)
            if cfg_value is not None
            else (profile.default_cfg_value if profile else self.settings.default_cfg_value)
        )
        eff_steps = (
            int(inference_timesteps)
            if inference_timesteps is not None
            else (
                profile.default_inference_timesteps
                if profile
                else self.settings.default_inference_timesteps
            )
        )
        eff_min_len = int(min_len) if min_len is not None else self.settings.default_min_len
        eff_max_len = int(max_len) if max_len is not None else self.settings.default_max_len
        eff_normalize = (
            bool(normalize) if normalize is not None else self.settings.default_normalize
        )
        eff_denoise = bool(denoise) if denoise is not None else self.settings.default_denoise
        eff_retry = (
            bool(retry_badcase)
            if retry_badcase is not None
            else self.settings.default_retry_badcase
        )
        eff_retry_max = (
            int(retry_badcase_max_times)
            if retry_badcase_max_times is not None
            else self.settings.default_retry_badcase_max_times
        )
        eff_retry_ratio = (
            float(retry_badcase_ratio_threshold)
            if retry_badcase_ratio_threshold is not None
            else self.settings.default_retry_badcase_ratio_threshold
        )

        has_ref = profile is not None or ref_wav is not None
        effective_mode, eff_prompt_text, eff_control = self._resolve_cloning_mode(
            cloning_mode,
            has_ref_audio=has_ref,
            prompt_text=resolved_prompt_text,
            control=resolved_control,
        )

        # Split only if genuinely exceeding chunk_max_chars; normal texts stay single-pass raw!
        raw_chunks = split_text_chunks(text, max_chars=self.settings.chunk_max_chars)
        if not raw_chunks:
            raise ValueError("Input text is empty after whitespace normalization.")

        temp_paths: List[str] = []
        wav_chunks: List[np.ndarray] = []
        last_seed: Optional[int] = seed

        try:
            with self._infer_lock:
                # Build or fetch cached prompt_cache once per request
                prompt_cache = None
                if profile is not None:
                    prompt_cache = self._get_or_build_profile_prompt_cache(
                        model,
                        profile,
                        effective_mode=effective_mode,
                        prompt_text=eff_prompt_text,
                        denoise=eff_denoise,
                    )
                elif ref_wav is not None:
                    assert ref_sr is not None
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        tmp_wav_path = tmp.name
                    temp_paths.append(tmp_wav_path)
                    sf.write(tmp_wav_path, ref_wav, ref_sr, format="WAV", subtype="PCM_16")

                    actual_ref_path = tmp_wav_path
                    if eff_denoise and getattr(model, "denoiser", None) is not None:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as dtmp:
                            denoised_path = dtmp.name
                        temp_paths.append(denoised_path)
                        model.denoiser.enhance(tmp_wav_path, output_path=denoised_path)
                        actual_ref_path = denoised_path

                    prompt_cache = self._build_prompt_cache_for_path(
                        model,
                        wav_path=actual_ref_path,
                        effective_mode=effective_mode,
                        prompt_text=eff_prompt_text,
                    )

                prefer_id = bool(
                    profile is not None
                    and profile.language.strip().lower() in {"id", "indonesian", "ms", "malay"}
                )
                for chunk_idx, chunk_text in enumerate(raw_chunks):
                    spoken_chunk = normalize_text_for_voxcpm2(
                        chunk_text,
                        enable_id_numbers=self.settings.normalize_id_numbers,
                        prefer_indonesian=prefer_id,
                    )
                    formatted_text, clean_ctrl = format_voxcpm2_text(spoken_chunk, eff_control)
                    eff_control = clean_ctrl

                    if eff_normalize:
                        if getattr(model, "text_normalizer", None) is None:
                            try:
                                from voxcpm.utils.text_normalize import TextNormalizer

                                model.text_normalizer = TextNormalizer()
                            except ImportError as exc:
                                raise ValueError(
                                    "normalize=True requires optional 'wetext' and 'inflect' packages "
                                    "(not installed by default on Python 3.13). Keep normalize=False (VoxCPM2 default)."
                                ) from exc
                        formatted_text = model.text_normalizer.normalize(formatted_text)

                    chunk_seed = (seed + chunk_idx) if seed is not None else None
                    if chunk_seed is not None:
                        random.seed(chunk_seed)
                        np.random.seed(chunk_seed)
                        torch.manual_seed(chunk_seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(chunk_seed)

                    gen_kwargs: Dict[str, Any] = {
                        "target_text": formatted_text,
                        "prompt_cache": prompt_cache,
                        "min_len": eff_min_len,
                        "max_len": eff_max_len,
                        "inference_timesteps": eff_steps,
                        "cfg_value": eff_cfg,
                        "retry_badcase": eff_retry,
                        "retry_badcase_max_times": eff_retry_max,
                        "retry_badcase_ratio_threshold": eff_retry_ratio,
                    }
                    sig_target = getattr(
                        tts_model,
                        "_generate_with_prompt_cache",
                        tts_model.generate_with_prompt_cache,
                    )
                    if "seed" in inspect.signature(sig_target).parameters:
                        gen_kwargs["seed"] = chunk_seed

                    wav_tensor, _, _ = tts_model.generate_with_prompt_cache(**gen_kwargs)
                    wav_np = wav_tensor.squeeze(0).detach().cpu().float().numpy()
                    wav_chunks.append(wav_np)
                    last_seed = getattr(tts_model, "last_successful_seed", chunk_seed)
        finally:
            for p in temp_paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass

        combined = stitch_audio_chunks(
            wav_chunks,
            sample_rate=sample_rate,
            pause_ms=self.settings.chunk_pause_ms,
        )
        if abs(speed - 1.0) >= 1e-3:
            combined = adjust_speed(combined, sample_rate, speed)

        eff_audio_profile = (audio_profile or self.settings.default_audio_profile).strip().lower()
        combined = master_speech_audio(
            combined,
            sample_rate=sample_rate,
            profile=eff_audio_profile,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return SynthesisResult(
            wav=combined,
            sample_rate=sample_rate,
            model_id=self.settings.model_id,
            mode=effective_mode,
            voice_label=voice_label,
            chunks_count=len(raw_chunks),
            elapsed_ms=elapsed_ms,
            cfg_value=eff_cfg,
            inference_timesteps=eff_steps,
            seed=last_seed,
            control=eff_control,
            audio_profile=eff_audio_profile,
        )

    async def synthesize(self, **kwargs) -> SynthesisResult:
        return await self._run_queued(self._synthesize_sync, **kwargs)
