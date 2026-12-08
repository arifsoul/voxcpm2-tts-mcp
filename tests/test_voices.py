"""Tests verifying compatibility with the 22 voices copied from chatterbox-tts-mcp/data/voices."""

from __future__ import annotations

from pathlib import Path

from app.core.voice_store import VoiceStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_VOICES_DIR = PROJECT_ROOT / "data" / "voices"


def test_copied_chatterbox_voices_load_cleanly() -> None:
    store = VoiceStore(REAL_VOICES_DIR)
    voices = store.list_all()
    assert len(voices) >= 22

    # Spot-check known voices by name (case-insensitive)
    for expected in ("ahmad", "bram", "cahaya"):
        prof = store.get(expected)
        assert prof is not None, f"Expected copied voice '{expected}' in {REAL_VOICES_DIR}"
        assert Path(prof.audio_path).exists()
        assert prof.default_cfg_value == 2.0
        assert prof.default_inference_timesteps == 10

    # Bilingual ID/EN character search works on copied voices
    warm_matches = store.search(query="hangat tenang")
    assert len(warm_matches) > 0
    assert warm_matches[0][1] > 0.0
