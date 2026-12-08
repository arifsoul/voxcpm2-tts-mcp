"""Persistent cloned voice profile storage with in-memory VoxCPM2 prompt_cache caching."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from app.core.voice_analyzer import match_voices_by_query

logger = logging.getLogger(__name__)


@dataclass
class VoiceProfile:
    voice_id: str
    name: str
    description: Optional[str]
    language: str
    prompt_text: Optional[str]
    default_cfg_value: float
    default_inference_timesteps: int
    default_control: Optional[str]
    duration_seconds: float
    sample_rate: int
    created_at: str
    audio_path: str

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "name": self.name,
            "description": self.description,
            "language": self.language,
            "prompt_text": self.prompt_text,
            "default_cfg_value": self.default_cfg_value,
            "default_inference_timesteps": self.default_inference_timesteps,
            "default_control": self.default_control,
            "duration_seconds": self.duration_seconds,
            "sample_rate": self.sample_rate,
            "created_at": self.created_at,
        }


class VoiceStore:
    """
    Stores reference WAVs + metadata under `<voices_dir>/<voice_id>/`.
    Fully backwards-compatible with voice directories copied from `chatterbox-tts-mcp/data/voices`.
    Caches precomputed VoxCPM2 `prompt_cache` dicts per `(voice_id, cache_key)` so repeated
    synthesis calls skip AudioVAE V2 encoding overhead.
    """

    def __init__(self, voices_dir: Path) -> None:
        self.voices_dir = Path(voices_dir)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._profiles: Dict[str, VoiceProfile] = {}
        self._prompt_cache: Dict[Tuple[str, str], Any] = {}
        self._load_all()

    def _load_all(self) -> None:
        with self._lock:
            self._profiles.clear()
            for entry in sorted(self.voices_dir.iterdir()):
                if not entry.is_dir():
                    continue
                meta_file = entry / "metadata.json"
                wav_file = entry / "reference.wav"
                if not meta_file.exists() or not wav_file.exists():
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    prompt_text_raw = meta.get("prompt_text")
                    prompt_text = (
                        str(prompt_text_raw).strip()
                        if prompt_text_raw and str(prompt_text_raw).strip()
                        else None
                    )
                    control_raw = meta.get("default_control")
                    default_control = (
                        str(control_raw).strip()
                        if control_raw and str(control_raw).strip()
                        else None
                    )
                    profile = VoiceProfile(
                        voice_id=meta["voice_id"],
                        name=meta["name"],
                        description=meta.get("description"),
                        language=meta.get("language", "id"),
                        prompt_text=prompt_text,
                        default_cfg_value=float(meta.get("default_cfg_value", 2.0)),
                        default_inference_timesteps=int(
                            meta.get("default_inference_timesteps", 10)
                        ),
                        default_control=default_control,
                        duration_seconds=float(meta.get("duration_seconds", 0.0)),
                        sample_rate=int(meta.get("sample_rate", 24000)),
                        created_at=meta.get("created_at", ""),
                        audio_path=str(wav_file),
                    )
                    self._profiles[profile.voice_id] = profile
                except Exception as exc:
                    logger.warning("Skipping corrupt voice profile %s: %s", entry, exc)

    def create(
        self,
        name: str,
        wav: np.ndarray,
        sample_rate: int,
        duration_seconds: float,
        language: str = "id",
        description: Optional[str] = None,
        prompt_text: Optional[str] = None,
        default_cfg_value: float = 2.0,
        default_inference_timesteps: int = 10,
        default_control: Optional[str] = None,
    ) -> VoiceProfile:
        with self._lock:
            voice_id = f"voice_{secrets.token_hex(6)}"
            voice_dir = self.voices_dir / voice_id
            voice_dir.mkdir(parents=True, exist_ok=True)

            wav_path = voice_dir / "reference.wav"
            sf.write(wav_path, wav, sample_rate, format="WAV", subtype="PCM_16")

            profile = VoiceProfile(
                voice_id=voice_id,
                name=name.strip(),
                description=description.strip() if description and description.strip() else None,
                language=language or "id",
                prompt_text=prompt_text.strip() if prompt_text and prompt_text.strip() else None,
                default_cfg_value=float(default_cfg_value),
                default_inference_timesteps=int(default_inference_timesteps),
                default_control=(
                    default_control.strip()
                    if default_control and default_control.strip()
                    else None
                ),
                duration_seconds=duration_seconds,
                sample_rate=sample_rate,
                created_at=datetime.now(timezone.utc).isoformat(),
                audio_path=str(wav_path),
            )
            meta_dict = asdict(profile)
            meta_dict.pop("audio_path", None)
            (voice_dir / "metadata.json").write_text(
                json.dumps(meta_dict, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._profiles[voice_id] = profile
            return profile

    def reload(self) -> int:
        """Reload voice profiles from disk (preserving prompt caches for unchanged voices)."""
        with self._lock:
            prev_ids = set(self._profiles.keys())
            self._load_all()
            curr_ids = set(self._profiles.keys())
            for removed in prev_ids - curr_ids:
                self._invalidate_prompt_cache(removed)
            return len(self._profiles)

    def _sync_if_new_on_disk(self) -> None:
        """Lightweight directory scan so voices copied into Drive are picked up without restarting."""
        try:
            disk_dirs = {
                p.name
                for p in self.voices_dir.iterdir()
                if p.is_dir()
                and (p / "metadata.json").exists()
                and (p / "reference.wav").exists()
            }
            if disk_dirs != set(self._profiles.keys()):
                self.reload()
        except OSError:
            pass

    def get(self, voice_id: str) -> Optional[VoiceProfile]:
        with self._lock:
            self._sync_if_new_on_disk()
            direct = self._profiles.get(voice_id)
            if direct is not None:
                return direct
            low = voice_id.strip().lower()
            for profile in self._profiles.values():
                if profile.name.lower() == low:
                    return profile
            return None

    def has(self, voice_id: str) -> bool:
        return self.get(voice_id) is not None

    def list_all(self) -> List[VoiceProfile]:
        with self._lock:
            self._sync_if_new_on_disk()
            return sorted(
                self._profiles.values(),
                key=lambda p: p.created_at,
                reverse=True,
            )

    def update(
        self,
        voice_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        language: Optional[str] = None,
        prompt_text: Optional[str] = None,
        default_cfg_value: Optional[float] = None,
        default_inference_timesteps: Optional[int] = None,
        default_control: Optional[str] = None,
    ) -> Optional[VoiceProfile]:
        """Update a voice profile's metadata (name, description, prompt_text, VoxCPM2 defaults)."""
        with self._lock:
            profile = self.get(voice_id)
            if profile is None:
                return None

            if name is not None and name.strip():
                profile.name = name.strip()
            if description is not None:
                cleaned = description.strip()
                profile.description = cleaned if cleaned else None
            if language is not None and language.strip():
                profile.language = language.strip()
            if prompt_text is not None:
                cleaned_pt = prompt_text.strip()
                profile.prompt_text = cleaned_pt if cleaned_pt else None
                self._invalidate_prompt_cache(profile.voice_id)
            if default_cfg_value is not None:
                profile.default_cfg_value = float(default_cfg_value)
            if default_inference_timesteps is not None:
                profile.default_inference_timesteps = int(default_inference_timesteps)
            if default_control is not None:
                cleaned_ctrl = default_control.strip()
                profile.default_control = cleaned_ctrl if cleaned_ctrl else None

            voice_dir = self.voices_dir / profile.voice_id
            meta_dict = asdict(profile)
            meta_dict.pop("audio_path", None)
            (voice_dir / "metadata.json").write_text(
                json.dumps(meta_dict, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._profiles[profile.voice_id] = profile
            return profile

    def search(
        self,
        query: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[Tuple[VoiceProfile, float, List[str]]]:
        """Filter and rank registered voices by bilingual ID/EN character query & language."""
        profiles = self.list_all()
        return match_voices_by_query(profiles, query=query, language=language)

    def delete(self, voice_id: str) -> bool:
        with self._lock:
            profile = self.get(voice_id)
            if profile is None:
                return False
            actual_id = profile.voice_id
            self._profiles.pop(actual_id, None)
            self._invalidate_prompt_cache(actual_id)
            voice_dir = self.voices_dir / actual_id
            if voice_dir.exists():
                shutil.rmtree(voice_dir, ignore_errors=True)
            return True

    def get_cached_prompt(self, voice_id: str, cache_key: str) -> Optional[Any]:
        with self._lock:
            return self._prompt_cache.get((voice_id, cache_key))

    def set_cached_prompt(self, voice_id: str, cache_key: str, prompt_cache: Any) -> None:
        with self._lock:
            self._prompt_cache[(voice_id, cache_key)] = prompt_cache

    def _invalidate_prompt_cache(self, voice_id: str) -> None:
        stale = [k for k in self._prompt_cache if k[0] == voice_id]
        for k in stale:
            self._prompt_cache.pop(k, None)

    def clear_prompt_cache(self) -> None:
        with self._lock:
            self._prompt_cache.clear()
