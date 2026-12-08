"""Tests for the thin VoxCPM2 MCP server wrapper against an in-process TestClient."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import mcp_server.server as mcp_srv
from app.config import Settings
from app.main import create_app


def _write_wav(path: Path, duration_sec: float = 2.0, sr: int = 24000) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * 190.0 * t)).astype(np.float32)
    sf.write(path, wav, sr, format="WAV", subtype="PCM_16")
    return path


@pytest.fixture()
def mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_MODELS_DIR=str(tmp_path / "models"),
        HF_HOME=str(tmp_path / "hf_cache"),
        TTS_AUTH_ENABLED=True,
        TTS_API_KEY="vcpm_live_mcp_test_key_999999",
        TTS_ADMIN_API_KEY="vcpm_admin_mcp_test_key_999999",
        TTS_PRELOAD_MODEL=True,
    )
    app = create_app(settings)
    cfg_file = tmp_path / "local_mcp_conn.json"
    monkeypatch.setenv("TTS_LOCAL_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("TTS_OUTPUT_DIR", str(tmp_path / "outputs"))
    mcp_srv._RUNTIME_CONFIG.clear()

    with TestClient(app) as client:
        monkeypatch.setattr(
            mcp_srv,
            "_build_client",
            lambda client_override=None, base_url_override=None, api_key_override=None: (
                client,
                False,
                {"Authorization": "Bearer vcpm_live_mcp_test_key_999999"},
            ),
        )
        yield client, tmp_path


def test_mcp_full_workflow(mcp_env) -> None:
    _, tmp_path = mcp_env

    # Configure dynamically
    cfg = mcp_srv.tts_configure(
        base_url="https://example.ngrok-free.app/docs",
        api_key="vcpm_live_mcp_test_key_999999",
        save=True,
        verify=True,
    )
    assert cfg["configured"] is True
    assert cfg["base_url"] == "https://example.ngrok-free.app"
    assert cfg["health"]["status"] == "ok"

    got = mcp_srv.tts_get_config()
    assert got["configured"] is True

    # List models & speakers
    cat = mcp_srv.tts_list_models_and_speakers()
    assert cat["models"][0]["id"] == "voxcpm2"

    # Synthesize default + Voice Design
    r_tts = mcp_srv.tts_synthesize(text="Halo dari MCP VoxCPM2.")
    assert Path(r_tts["saved_path"]).exists()
    assert r_tts["sample_rate"] == "48000"
    assert r_tts["mode"] == "tts"
    assert r_tts["audio_profile"] == "warm"

    r_vd = mcp_srv.tts_voice_design(
        text="Ini uji Voice Design lewat MCP.",
        control="Warm Indonesian storyteller",
        seed=7,
    )
    assert Path(r_vd["saved_path"]).exists()
    assert r_vd["mode"] == "voice_design"
    assert r_vd["seed"] == "7"
    assert r_vd["audio_profile"] == "warm"

    # Register voice, list/search, update, clone (profile & one-shot), delete
    sample_wav = _write_wav(tmp_path / "sample.wav")
    reg = mcp_srv.tts_register_voice(
        name="Cahaya_MCP",
        ref_audio_path=str(sample_wav),
        description="Wanita muda, suara hangat, ramah, jelas",
    )
    vid = reg["voice_id"]

    listed = mcp_srv.tts_list_voices(query="hangat ramah")
    assert listed["total"] == 1
    assert "Cahaya_MCP" in listed["character_summary"]

    updated = mcp_srv.tts_update_voice(voice_id=vid, prompt_text="Halo saya Cahaya.")
    assert updated["prompt_text"] == "Halo saya Cahaya."

    # Controllable clone via control override
    r_ctrl = mcp_srv.tts_voice_clone(
        text="Tes kloning suara terkontrol.",
        voice_id="cahaya_mcp",
        control="calm and warm",
    )
    assert Path(r_ctrl["saved_path"]).exists()
    assert r_ctrl["mode"] == "reference"
    assert r_ctrl["audio_profile"] == "warm"

    # Ultimate clone using stored prompt_text
    r_ult = mcp_srv.tts_voice_clone(
        text="Tes Ultimate Cloning lewat MCP.",
        voice_id=vid,
    )
    assert Path(r_ult["saved_path"]).exists()
    assert r_ult["mode"] == "ref_continuation"
    assert r_ult["audio_profile"] == "warm"

    # One-shot clone from local WAV
    r_one = mcp_srv.tts_voice_clone(
        text="Tes one-shot clone.",
        ref_audio_path=str(sample_wav),
    )
    assert Path(r_one["saved_path"]).exists()
    assert r_one["audio_profile"] == "warm"

    # Delete voice
    del_res = mcp_srv.tts_delete_voice(voice_id=vid)
    assert del_res["deleted"] is True
