"""Audio decoding, validation, stitching, speed adjustment, and multi-format encoding (48kHz ready)."""

from __future__ import annotations

import base64
import io
import ipaddress
import logging
import math
import shutil
import socket
import subprocess
import tempfile
from typing import List, Literal, Optional, Tuple
from urllib.parse import urlparse

import httpx
import librosa
import numpy as np
import soundfile as sf
from scipy import signal

logger = logging.getLogger(__name__)

# VoxCPM2's AudioVAE V2 encodes reference audio at 16kHz and decodes output at 48kHz.
# Storing registered reference clips at 24kHz mono PCM16 matches chatterbox-tts-mcp
# voice profiles cleanly while resampling seamlessly inside VoxCPM2.
TARGET_REF_SAMPLE_RATE = 24000

AudioProfile = Literal["warm", "balanced", "raw"]
DEFAULT_AUDIO_PROFILE: AudioProfile = "warm"

MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}


class AudioProcessingError(ValueError):
    """Raised when input audio is invalid, unsupported, or violates limits."""


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise AudioProcessingError("Reference audio URL must be a valid http(s) URL.")
    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        raise AudioProcessingError("Localhost URLs are not permitted for reference audio.")
    try:
        infos = socket.getaddrinfo(hostname, None)
        for info in infos:
            ip_str = info[4][0]
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
            ):
                raise AudioProcessingError(
                    "Private or internal network URLs are not permitted for reference audio."
                )
    except socket.gaierror as exc:
        raise AudioProcessingError(f"Could not resolve URL host '{hostname}': {exc}") from exc


def decode_base64_audio(b64_data: str, max_bytes: int) -> bytes:
    raw_str = b64_data.strip()
    if raw_str.startswith("data:") and "," in raw_str:
        raw_str = raw_str.split(",", 1)[1]
    try:
        raw = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise AudioProcessingError(f"Invalid base64 reference audio: {exc}") from exc
    if not raw:
        raise AudioProcessingError("Decoded base64 audio is empty.")
    if len(raw) > max_bytes:
        raise AudioProcessingError(
            f"Reference audio exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    return raw


async def fetch_url_audio(url: str, max_bytes: int, timeout: float = 20.0) -> bytes:
    _validate_public_url(url)
    chunks: List[bytes] = []
    total = 0
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise AudioProcessingError(
                            f"Downloaded reference audio exceeds {max_bytes // (1024 * 1024)} MB."
                        )
                    chunks.append(chunk)
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to download reference audio URL: {exc}") from exc

    data = b"".join(chunks)
    if not data:
        raise AudioProcessingError("Downloaded reference audio is empty.")
    return data


def load_and_normalize_reference_audio(
    raw_bytes: bytes,
    min_seconds: float = 1.0,
    max_seconds: float = 60.0,
    target_sr: int = TARGET_REF_SAMPLE_RATE,
) -> Tuple[np.ndarray, int, float]:
    """
    Decode arbitrary audio bytes (WAV, MP3, OGG, FLAC, M4A, WebM) into a clean
    mono float32 waveform at `target_sr` Hz and validate its duration.
    """
    if not raw_bytes:
        raise AudioProcessingError("Reference audio payload is empty.")

    wav: Optional[np.ndarray] = None
    sr: int = target_sr

    try:
        data, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        wav = np.asarray(data, dtype=np.float32)
        sr = int(orig_sr)
    except Exception:
        wav = None

    if wav is None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise AudioProcessingError(
                "Unsupported audio container and ffmpeg is not installed on the server."
            )
        with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as in_tmp, tempfile.NamedTemporaryFile(
            suffix=".wav", delete=True
        ) as out_tmp:
            in_tmp.write(raw_bytes)
            in_tmp.flush()
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                in_tmp.name,
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-f",
                "wav",
                out_tmp.name,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise AudioProcessingError(
                    f"Unable to decode reference audio with ffmpeg: {proc.stderr[-300:]}"
                )
            data, orig_sr = sf.read(out_tmp.name, dtype="float32", always_2d=False)
            wav = np.asarray(data, dtype=np.float32)
            sr = int(orig_sr)

    if wav.ndim > 1:
        wav = np.mean(wav, axis=1, dtype=np.float32)

    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    duration = float(len(wav)) / float(sr) if sr > 0 else 0.0
    if duration < min_seconds:
        raise AudioProcessingError(
            f"Reference audio is too short ({duration:.2f}s). Minimum is {min_seconds:.1f}s (5-15s recommended)."
        )
    if duration > max_seconds:
        raise AudioProcessingError(
            f"Reference audio is too long ({duration:.2f}s). Maximum allowed is {max_seconds:.1f}s."
        )

    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak < 1e-5:
        raise AudioProcessingError("Reference audio appears to be completely silent.")
    if peak > 0.98:
        wav = (wav / peak) * 0.95

    return wav, sr, round(duration, 3)


def stitch_audio_chunks(
    chunks: List[np.ndarray],
    sample_rate: int,
    pause_ms: int = 150,
    fade_ms: int = 10,
) -> np.ndarray:
    """Concatenate multi-chunk waveforms cleanly. Single-chunk output is returned untouched."""
    clean_chunks: List[np.ndarray] = []
    for chunk in chunks:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.squeeze(arr)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=0, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if len(arr) > 0:
            clean_chunks.append(arr)

    if not clean_chunks:
        return np.zeros(int(sample_rate * 0.1), dtype=np.float32)

    # Preserve single-chunk native VoxCPM2 output completely untouched
    if len(clean_chunks) == 1:
        return clean_chunks[0].astype(np.float32)

    fade_samples = min(int(sample_rate * (fade_ms / 1000.0)), 1024) if fade_ms > 0 else 0
    pieces: List[np.ndarray] = []
    for idx, arr in enumerate(clean_chunks):
        piece = arr.copy()
        if fade_samples > 0 and len(piece) > fade_samples * 2:
            fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
            fade_out = fade_in[::-1]
            piece[:fade_samples] *= fade_in
            piece[-fade_samples:] *= fade_out
        pieces.append(piece)
        if idx < len(clean_chunks) - 1 and pause_ms > 0:
            pieces.append(np.zeros(int(sample_rate * (pause_ms / 1000.0)), dtype=np.float32))

    combined = np.concatenate(pieces, axis=0)
    peak = float(np.max(np.abs(combined))) if len(combined) else 0.0
    if peak > 0.99:
        combined = (combined / peak) * 0.98
    return combined.astype(np.float32)


def adjust_speed(wav: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Pitch-preserving time stretch when speed != 1.0."""
    if abs(speed - 1.0) < 1e-3:
        return wav
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            in_buf = io.BytesIO()
            sf.write(in_buf, np.clip(wav, -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-filter:a",
                f"atempo={speed:.4f}",
                "-f",
                "wav",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, input=in_buf.getvalue(), capture_output=True, check=False)
            if proc.returncode == 0 and proc.stdout:
                out_wav, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
                return np.asarray(out_wav, dtype=np.float32)
        except Exception as exc:
            logger.warning("ffmpeg atempo failed, falling back to librosa: %s", exc)

    return librosa.effects.time_stretch(wav.astype(np.float32), rate=speed).astype(np.float32)


def _biquad_peaking_sos(fc: float, gain_db: float, q: float, fs: int) -> np.ndarray:
    """Audio EQ Cookbook peaking biquad filter as a 1x6 SOS matrix."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(fs)
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_high_shelf_sos(fc: float, gain_db: float, slope: float, fs: int) -> np.ndarray:
    """Audio EQ Cookbook high-shelf biquad filter as a 1x6 SOS matrix."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(fs)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt(max((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0, 1e-12))
    sq = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def master_speech_audio(
    wav: np.ndarray,
    sample_rate: int,
    profile: str = DEFAULT_AUDIO_PROFILE,
) -> np.ndarray:
    """
    Standardize speech frequency response and loudness across all TTS/MCP calls:
      - 'warm' (default, adem & non-fatiguing):
          * DC offset removal + 80 Hz zero-phase high-pass (cleans sub-bass rumble)
          * +1.8 dB warmth body at 200 Hz (Q=0.8)
          * -2.2 dB ear-fatigue presence soften at 3.2 kHz (Q=1.0)
          * -2.8 dB sibilance de-ess at 6.5 kHz (Q=1.2)
          * -2.5 dB silky high-shelf roll-off above 8.5 kHz (S=0.7)
          * 13.5 kHz gentle anti-fizz low-pass (removes neural vocoder hiss at 48kHz)
          * Active-speech RMS normalization to -18.5 dBFS (consistent volume across voices)
          * Smooth soft-knee peak limiter (-3.0 dBFS threshold, -1.5 dBFS ceiling)
          * 5 ms fade-in / 15 ms fade-out anti-click edges
      - 'balanced':
          * 80 Hz HPF + light 6.8 kHz de-ess (-1.5 dB) + -1.0 dB shelf @ 10 kHz + 16 kHz LPF
          * Active-speech RMS normalization to -18.0 dBFS + soft-knee limiter (-1.5 dBFS ceiling)
      - 'raw':
          * Untouched native VoxCPM2 output (NaN/inf sanitized only).
    """
    prof = (profile or DEFAULT_AUDIO_PROFILE).strip().lower()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=0, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if prof == "raw" or len(arr) < 64 or sample_rate <= 0:
        return arr

    if prof not in {"warm", "balanced"}:
        raise AudioProcessingError(
            f"Unsupported audio_profile '{profile}'. Choose one of: warm, balanced, raw."
        )

    peak_in = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak_in < 1e-6:
        return arr

    x = arr.astype(np.float64)
    x = x - float(np.mean(x))
    nyquist = 0.5 * float(sample_rate)

    # 1. Zero-phase 80 Hz high-pass filter to remove sub-bass rumble / thump
    if 80.0 < nyquist * 0.8 and len(x) > 32:
        sos_hp = signal.butter(2, 80.0, btype="highpass", fs=sample_rate, output="sos")
        x = signal.sosfiltfilt(sos_hp, x)

    # 2. Tonal shaping EQ chain
    eq_sections: List[np.ndarray] = []
    if prof == "warm":
        if 200.0 < nyquist * 0.9:
            eq_sections.append(_biquad_peaking_sos(200.0, +1.8, 0.8, sample_rate))
        if 3200.0 < nyquist * 0.9:
            eq_sections.append(_biquad_peaking_sos(3200.0, -2.2, 1.0, sample_rate))
        if 6500.0 < nyquist * 0.9:
            eq_sections.append(_biquad_peaking_sos(6500.0, -2.8, 1.2, sample_rate))
        if 8500.0 < nyquist * 0.9:
            eq_sections.append(_biquad_high_shelf_sos(8500.0, -2.5, 0.7, sample_rate))
        lpf_cutoff = 13500.0
        target_rms_db = -18.5
    else:  # balanced
        if 6800.0 < nyquist * 0.9:
            eq_sections.append(_biquad_peaking_sos(6800.0, -1.5, 1.2, sample_rate))
        if 10000.0 < nyquist * 0.9:
            eq_sections.append(_biquad_high_shelf_sos(10000.0, -1.0, 0.7, sample_rate))
        lpf_cutoff = 16000.0
        target_rms_db = -18.0

    if eq_sections:
        x = signal.sosfilt(np.vstack(eq_sections), x)

    # 3. Gentle zero-phase anti-fizz low-pass filter for 48kHz neural vocoder smoothness
    if lpf_cutoff < nyquist * 0.92 and len(x) > 32:
        sos_lp = signal.butter(2, lpf_cutoff, btype="lowpass", fs=sample_rate, output="sos")
        x = signal.sosfiltfilt(sos_lp, x)

    # 4. Active-speech RMS loudness standardization (ignores leading/trailing silences)
    frame_len = max(1, int(sample_rate * 0.05))
    n_frames = len(x) // frame_len
    if n_frames > 0:
        frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        peak_frame_rms = float(np.max(frame_rms))
        active = frame_rms[frame_rms > peak_frame_rms * 0.1]
        active_rms = (
            float(np.sqrt(np.mean(active * active)))
            if len(active) > 0
            else float(np.sqrt(np.mean(x * x)))
        )
    else:
        active_rms = float(np.sqrt(np.mean(x * x)))

    if active_rms > 1e-6:
        target_rms = 10.0 ** (target_rms_db / 20.0)
        max_boost = 10.0 ** (16.0 / 20.0)
        gain = min(target_rms / active_rms, max_boost)
        x = x * gain

    # 5. Smooth soft-knee peak limiter (-3.0 dBFS threshold, -1.5 dBFS ceiling)
    thresh = 10.0 ** (-3.0 / 20.0)
    ceiling = 10.0 ** (-1.5 / 20.0)
    headroom = ceiling - thresh
    mag = np.abs(x)
    over = mag > thresh
    if np.any(over):
        x[over] = np.sign(x[over]) * (thresh + headroom * np.tanh((mag[over] - thresh) / headroom))

    # 6. Anti-click cosine fades (5 ms in, 15 ms out)
    fade_in = min(int(sample_rate * 0.005), len(x) // 4)
    fade_out = min(int(sample_rate * 0.015), len(x) // 4)
    if fade_in > 0:
        x[:fade_in] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in, dtype=np.float64)))
    if fade_out > 0:
        x[-fade_out:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out, dtype=np.float64)))

    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def encode_audio(
    wav: np.ndarray,
    sample_rate: int,
    fmt: str = "wav",
) -> Tuple[bytes, str]:
    """Encode float32 waveform into the requested output format and return (bytes, mime_type)."""
    fmt_norm = fmt.lower().strip()
    if fmt_norm not in MIME_TYPES:
        raise AudioProcessingError(f"Unsupported output format '{fmt}'.")

    clipped = np.clip(wav.astype(np.float32), -1.0, 1.0)

    if fmt_norm == "pcm":
        pcm16 = (clipped * 32767.0).astype("<i2")
        return pcm16.tobytes(), MIME_TYPES["pcm"]

    if fmt_norm == "wav":
        buf = io.BytesIO()
        sf.write(buf, clipped, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), MIME_TYPES["wav"]

    if fmt_norm == "flac":
        buf = io.BytesIO()
        sf.write(buf, clipped, sample_rate, format="FLAC", subtype="PCM_16")
        return buf.getvalue(), MIME_TYPES["flac"]

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        if fmt_norm == "ogg":
            buf = io.BytesIO()
            sf.write(buf, clipped, sample_rate, format="OGG", subtype="VORBIS")
            return buf.getvalue(), MIME_TYPES["ogg"]
        raise AudioProcessingError(
            f"Format '{fmt_norm}' requires ffmpeg, which was not found on PATH."
        )

    wav_buf = io.BytesIO()
    sf.write(wav_buf, clipped, sample_rate, format="WAV", subtype="PCM_16")

    if fmt_norm == "mp3":
        out_args = ["-codec:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"]
    elif fmt_norm in {"ogg", "opus"}:
        out_args = ["-codec:a", "libopus", "-b:a", "128k", "-f", "ogg"]
    else:
        raise AudioProcessingError(f"Unsupported format '{fmt_norm}'.")

    cmd = [ffmpeg_bin, "-y", "-f", "wav", "-i", "pipe:0", *out_args, "pipe:1"]
    proc = subprocess.run(cmd, input=wav_buf.getvalue(), capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise AudioProcessingError(
            f"ffmpeg encoding to {fmt_norm} failed: {proc.stderr.decode('utf-8', 'ignore')[-300:]}"
        )
    return proc.stdout, MIME_TYPES[fmt_norm]
