"""Integration tests for VoxCPM2-TTS FastAPI endpoints using the lightweight mock backend."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 24000, freq: float = 220.0) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wav = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def test_client(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_MODELS_DIR=str(tmp_path / "models"),
        HF_HOME=str(tmp_path / "hf_cache"),
        TTS_AUTH_ENABLED=True,
        TTS_API_KEY="vcpm_live_test_client_key_123456",
        TTS_ADMIN_API_KEY="vcpm_admin_test_admin_key_123456",
        TTS_PRELOAD_MODEL=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


CLIENT_HEADERS = {"Authorization": "Bearer vcpm_live_test_client_key_123456"}
ADMIN_HEADERS = {"Authorization": "Bearer vcpm_admin_test_admin_key_123456"}


def test_health_and_discovery(test_client: TestClient) -> None:
    r = test_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend"] == "mock"
    assert body["model_id"] == "openbmb/VoxCPM2"
    assert body["loaded_models"] == ["voxcpm2"]

    # Auth required for /v1/models
    assert test_client.get("/v1/models").status_code == 401

    rm = test_client.get("/v1/models", headers=CLIENT_HEADERS)
    assert rm.status_code == 200
    m = rm.json()["models"][0]
    assert m["id"] == "voxcpm2"
    assert m["sample_rate"] == 48000
    assert m["defaults"]["cfg_value"] == 2.0
    assert m["defaults"]["inference_timesteps"] == 10
    assert m["defaults"]["normalize"] is False
    assert m["defaults"]["retry_badcase"] is True
    assert "Indonesian" in rm.json()["supported_languages"]


def test_default_tts_and_voice_design(test_client: TestClient) -> None:
    # Default TTS (48kHz native)
    r = test_client.post(
        "/v1/tts/synthesize",
        headers=CLIENT_HEADERS,
        json={"text": "Halo semuanya, ini uji default VoxCPM2.", "response_format": "wav"},
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Sample-Rate"] == "48000"
    assert r.headers["X-TTS-Mode"] == "tts"
    assert r.headers["X-TTS-CFG-Value"] == "2.0"
    assert r.headers["X-TTS-Timesteps"] == "10"
    assert r.headers["X-TTS-Audio-Profile"] == "warm"
    wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
    assert sr == 48000
    assert len(wav) > 0
    assert float(np.max(np.abs(wav))) <= 0.86  # soft-knee limiter ceiling <= -1.5 dBFS

    # Explicit raw audio profile override
    r_raw = test_client.post(
        "/v1/tts/synthesize",
        headers=CLIENT_HEADERS,
        json={"text": "Uji mode raw tanpa mastering.", "audio_profile": "raw", "response_format": "wav"},
    )
    assert r_raw.status_code == 200
    assert r_raw.headers["X-TTS-Audio-Profile"] == "raw"

    # Dedicated Voice Design endpoint
    rd = test_client.post(
        "/v1/tts/voice-design",
        headers=CLIENT_HEADERS,
        json={
            "text": "Selamat datang di VoxCPM2 Voice Design!",
            "control": "A young woman, gentle and warm voice",
            "seed": 42,
            "response_format": "wav",
        },
    )
    assert rd.status_code == 200
    assert rd.headers["X-TTS-Mode"] == "voice_design"
    assert rd.headers["X-TTS-Seed"] == "42"
    assert "gentle and warm" in rd.headers["X-TTS-Control"]


def test_openai_compatible_speech_and_instructions(test_client: TestClient) -> None:
    r = test_client.post(
        "/v1/audio/speech",
        headers=CLIENT_HEADERS,
        json={
            "model": "voxcpm2",
            "voice": "nova",
            "input": "Hello from VoxCPM2 via OpenAI compatible API.",
            "response_format": "wav",
        },
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Voice"] == "nova"
    assert r.headers["X-TTS-Mode"] == "voice_design"

    r2 = test_client.post(
        "/v1/audio/speech",
        headers=CLIENT_HEADERS,
        json={
            "model": "voxcpm2",
            "voice": "default",
            "instructions": "Calm radio announcer",
            "input": "Testing OpenAI instructions mapping.",
            "response_format": "pcm",
        },
    )
    assert r2.status_code == 200
    assert r2.headers["X-TTS-Control"] == "Calm radio announcer"
    assert len(r2.content) > 100


def test_voice_registration_controllable_and_ultimate_cloning(test_client: TestClient) -> None:
    wav_bytes = _make_wav_bytes(duration_sec=3.0, sr=24000, freq=140.0)

    # 1. Register voice via multipart upload without description -> auto_describe triggers
    reg = test_client.post(
        "/v1/voices",
        headers=CLIENT_HEADERS,
        data={"name": "Bram_Test", "language": "id"},
        files={"ref_audio": ("bram.wav", wav_bytes, "audio/wav")},
    )
    assert reg.status_code == 201
    profile = reg.json()
    vid = profile["voice_id"]
    assert profile["name"] == "Bram_Test"
    assert profile["description"]
    assert profile["default_cfg_value"] == 2.0
    assert profile["default_inference_timesteps"] == 10

    # 2. Controllable Voice Cloning (no transcript, with style control)
    rc = test_client.post(
        "/v1/tts/voice-clone",
        headers=CLIENT_HEADERS,
        json={
            "text": "Halo semua, ini hasil kloning suara terkontrol.",
            "voice_id": "bram_test",
            "control": "slightly faster, cheerful tone",
            "response_format": "wav",
        },
    )
    assert rc.status_code == 200
    assert rc.headers["X-TTS-Mode"] == "reference"
    assert rc.headers["X-TTS-Voice"] == "Bram_Test"
    assert rc.headers["X-TTS-Control"] == "slightly faster, cheerful tone"

    # 3. Update voice with prompt_text -> auto switches to Ultimate Cloning when no control
    upd = test_client.patch(
        f"/v1/voices/{vid}",
        headers=CLIENT_HEADERS,
        json={
            "description": "Pria dewasa, suara hangat, tenang, cocok untuk narator",
            "prompt_text": "Halo nama saya Bram, ini adalah sampel suara saya.",
        },
    )
    assert upd.status_code == 200
    assert upd.json()["prompt_text"].startswith("Halo nama saya Bram")

    ru = test_client.post(
        "/v1/tts/voice-clone",
        headers=CLIENT_HEADERS,
        json={
            "text": "Dan ini lanjutan suara dengan mode Ultimate Cloning.",
            "voice_id": vid,
            "response_format": "wav",
        },
    )
    assert ru.status_code == 200
    assert ru.headers["X-TTS-Mode"] == "ref_continuation"

    # 4. Reject explicit ultimate mode combined with control
    bad = test_client.post(
        "/v1/tts/voice-clone",
        headers=CLIENT_HEADERS,
        json={
            "text": "Invalid combo",
            "voice_id": vid,
            "cloning_mode": "ultimate",
            "control": "cheerful",
            "response_format": "wav",
        },
    )
    assert bad.status_code == 400

    # 5. One-shot base64 and multipart upload cloning
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    r_b64 = test_client.post(
        "/v1/tts/voice-clone",
        headers=CLIENT_HEADERS,
        json={"text": "One-shot base64 test.", "ref_audio_base64": b64, "response_format": "wav"},
    )
    assert r_b64.status_code == 200
    assert r_b64.headers["X-TTS-Mode"] == "reference"

    r_up = test_client.post(
        "/v1/tts/voice-clone/upload",
        headers=CLIENT_HEADERS,
        data={"text": "One-shot upload test.", "response_format": "wav"},
        files={"ref_audio": ("ref.wav", wav_bytes, "audio/wav")},
    )
    assert r_up.status_code == 200
    assert r_up.headers["X-TTS-Voice"] == "oneshot_clone"

    # 6. Delete voice
    rd = test_client.delete(f"/v1/voices/{vid}", headers=CLIENT_HEADERS)
    assert rd.status_code == 200
    assert rd.json()["deleted"] is True


def test_admin_key_lifecycle(test_client: TestClient) -> None:
    assert test_client.get("/v1/admin/keys", headers=CLIENT_HEADERS).status_code == 403
    r_create = test_client.post(
        "/v1/admin/keys",
        headers=ADMIN_HEADERS,
        json={"name": "mcp-laptop", "role": "client", "rate_limit_rpm": 120},
    )
    assert r_create.status_code == 201
    created = r_create.json()
    assert created["api_key"].startswith("vcpm_live_")

    # New key works
    r_ok = test_client.get("/v1/models", headers={"X-API-Key": created["api_key"]})
    assert r_ok.status_code == 200

    # Revoke key
    r_rev = test_client.delete(f"/v1/admin/keys/{created['key_id']}", headers=ADMIN_HEADERS)
    assert r_rev.status_code == 200
    assert r_rev.json()["revoked"] is True
    assert test_client.get("/v1/models", headers={"X-API-Key": created["api_key"]}).status_code == 401


def test_warm_audio_mastering_standardizes_frequency_and_loudness() -> None:
    from app.core.audio import master_speech_audio

    sr = 48000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    # Mix sub-bass rumble (40 Hz), warm body (200 Hz), harsh presence (3200 Hz), sibilance (6500 Hz)
    raw = (
        0.35 * np.sin(2.0 * np.pi * 40.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 200.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 3200.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 6500.0 * t)
    ).astype(np.float32)

    warm_loud = master_speech_audio(raw, sr, profile="warm")
    warm_quiet = master_speech_audio(raw * 0.15, sr, profile="warm")
    untouched = master_speech_audio(raw, sr, profile="raw")

    np.testing.assert_allclose(untouched, raw, atol=1e-6)

    # Loudness standardized across quiet and loud inputs within 0.5 dB
    rms_loud = 20.0 * np.log10(float(np.sqrt(np.mean(warm_loud ** 2))))
    rms_quiet = 20.0 * np.log10(float(np.sqrt(np.mean(warm_quiet ** 2))))
    assert abs(rms_loud - rms_quiet) < 0.5
    assert -20.5 <= rms_loud <= -17.0
    assert float(np.max(np.abs(warm_loud))) <= 0.86

    # Frequency check: sub-bass (<80Hz) & sibilance (6.5kHz) attenuated relative to warm body (200Hz)
    spec_in = np.abs(np.fft.rfft(raw))
    spec_out = np.abs(np.fft.rfft(warm_loud))
    freqs = np.fft.rfftfreq(len(raw), 1.0 / sr)
    idx_40 = int(np.argmin(np.abs(freqs - 40.0)))
    idx_200 = int(np.argmin(np.abs(freqs - 200.0)))
    idx_6500 = int(np.argmin(np.abs(freqs - 6500.0)))
    assert (spec_out[idx_40] / spec_out[idx_200]) < (spec_in[idx_40] / spec_in[idx_200]) * 0.35
    assert (spec_out[idx_6500] / spec_out[idx_200]) < (spec_in[idx_6500] / spec_in[idx_200]) * 0.70


def test_indonesian_number_normalizer_and_multilingual_safety() -> None:
    from app.core.text_normalizer import normalize_text_for_voxcpm2

    s1 = normalize_text_for_voxcpm2(
        "Harga paket ini Rp 150.000 di tahun 2026 dengan diskon 12,5%!"
    )
    assert "seratus lima puluh ribu rupiah" in s1
    assert "dua ribu dua puluh enam" in s1
    assert "dua belas koma lima persen" in s1

    s2 = normalize_text_for_voxcpm2(
        "Suhu 36,5°C pukul 08:30 WIB, audio 48kHz, tanggal 17/08/1945, urutan ke-2."
    )
    assert "tiga puluh enam koma lima derajat celsius" in s2
    assert "pukul delapan lewat tiga puluh we i be" in s2
    assert "empat puluh delapan kilohertz" in s2
    assert "tujuh belas Agustus seribu sembilan ratus empat puluh lima" in s2
    assert "ke dua" in s2

    s3 = normalize_text_for_voxcpm2("Hubungi 0812-3456-7890 untuk kode 007 atau Rp 1,5jt.")
    assert "nol delapan satu dua, tiga empat lima enam, tujuh delapan sembilan nol" in s3
    assert "nol nol tujuh" in s3
    assert "satu koma lima juta rupiah" in s3

    # Pure English & CJK must remain untouched
    en = "Hello everyone, welcome to VoxCPM2 in 2026 with $50 discount!"
    assert normalize_text_for_voxcpm2(en) == en
    zh = "你好，2026年价格是150元。"
    assert normalize_text_for_voxcpm2(zh) == zh

    # Bare number with Indonesian voice profile fallback
    assert normalize_text_for_voxcpm2("2026", prefer_indonesian=True) == "dua ribu dua puluh enam"
