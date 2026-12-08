#!/usr/bin/env python3
"""
Thin MCP Server wrapper for VoxCPM2-TTS Production Runtime (`openbmb/VoxCPM2`).

Connects AI Agents (Antigravity, Claude Desktop, Cursor, etc.) to your remote
Colab / GPU VoxCPM2-TTS HTTP API using `TTS_BASE_URL` and `TTS_API_KEY`.

Supports:
  - 30-Language Multilingual TTS with 48kHz native studio-quality output (no language tag needed)
  - Voice Design: create any voice from a natural-language `control` description
  - Controllable Voice Cloning: isolated reference cloning (no transcript required) + optional `control`
  - Ultimate Cloning: audio continuation with reference audio + `prompt_text` transcript
  - Persistent Voice Registration & Bilingual Character Search (`tts_register_voice`, `tts_list_voices`, `tts_update_voice`)
  - Dynamic BASE_URL / API_KEY updates at runtime via `tts_configure`

Run:
  python3 mcp_server/server.py
  python3 mcp_server/server.py --transport streamable-http --host 127.0.0.1 --port 8001
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import httpx

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONN_FILE = PROJECT_ROOT / "data" / "secrets" / "runtime_connection.json"
DEFAULT_AUDIO_PROFILE: Literal["warm", "balanced", "raw"] = "warm"

_RUNTIME_CONFIG: Dict[str, str] = {}


def _local_config_path() -> Path:
    custom = os.getenv("TTS_LOCAL_CONFIG_PATH", "").strip()
    if custom:
        return Path(custom).expanduser().resolve()
    return (Path.home() / ".config" / "voxcpm2-tts-mcp" / "connection.json").resolve()


def _is_placeholder(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    upper = v.upper()
    return any(
        marker in upper
        for marker in ("GANTI-DENGAN", "GANTI_DENGAN", "REPLACE_WITH", "<YOUR-", "<BASE_URL>", "<API_KEY>")
    )


def _normalize_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    for suffix in ("/docs", "/health", "/v1"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)].rstrip("/")
    return clean


def _mask_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:10]}...{api_key[-4:]}"


def _read_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_local_config(base_url: str, api_key: str) -> Path:
    cfg_path = _local_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": base_url,
        "api_key": api_key,
        "updated_at": int(time.time()),
    }
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        cfg_path.chmod(0o600)
    except OSError:
        pass
    return cfg_path


def _resolve_connection(
    base_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> tuple[str, str, float]:
    """
    Load (base_url, api_key, timeout) with dynamic priority:
      1. Explicit per-call override (base_url / api_key argument)
      2. Active runtime override set via `tts_configure`
      3. Saved local config (~/.config/voxcpm2-tts-mcp/connection.json)
      4. Optional synced connection file (TTS_CONNECTION_FILE)
      5. Environment variables (TTS_BASE_URL / TTS_API_KEY)
      6. Project runtime_connection.json fallback
    """
    timeout = float(os.getenv("TTS_TIMEOUT", "300"))
    saved = _read_json_file(_local_config_path())

    synced_path_raw = os.getenv("TTS_CONNECTION_FILE", "").strip()
    synced = _read_json_file(Path(synced_path_raw).expanduser()) if synced_path_raw else {}
    default_conn = _read_json_file(DEFAULT_CONN_FILE)

    base_candidates = [
        base_url_override or "",
        _RUNTIME_CONFIG.get("base_url", ""),
        str(saved.get("base_url") or ""),
        str(synced.get("api_url") or synced.get("base_url") or ""),
        os.getenv("TTS_BASE_URL", ""),
        str(default_conn.get("api_url") or default_conn.get("local_url") or ""),
    ]
    key_candidates = [
        api_key_override or "",
        _RUNTIME_CONFIG.get("api_key", ""),
        str(saved.get("api_key") or ""),
        str(synced.get("api_key") or ""),
        os.getenv("TTS_API_KEY", ""),
        str(default_conn.get("api_key") or ""),
    ]

    base_url = next((_normalize_base_url(c) for c in base_candidates if not _is_placeholder(c)), "")
    api_key = next((c.strip() for c in key_candidates if not _is_placeholder(c)), "")

    if not base_url:
        raise RuntimeError(
            "TTS_BASE_URL belum dikonfigurasi. Panggil tool `tts_configure(base_url=..., api_key=...)` "
            "dengan URL ngrok & API Key terbaru dari Colab, atau kirim langsung parameter `base_url` dan `api_key`."
        )
    return base_url, api_key, timeout


def _build_client(
    client_override: Optional[httpx.Client] = None,
    base_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> tuple[httpx.Client, bool, Dict[str, str]]:
    if client_override is not None:
        _, api_key, _ = _resolve_connection(base_url_override, api_key_override)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return client_override, False, headers

    base_url, api_key, timeout = _resolve_connection(base_url_override, api_key_override)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.Client(
        base_url=base_url,
        headers={"ngrok-skip-browser-warning": "true"},
        timeout=timeout,
        follow_redirects=True,
    )
    return client, True, headers


def _get_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[httpx.Client, bool, Dict[str, str]]:
    if base_url is None and api_key is None:
        return _build_client()
    return _build_client(base_url_override=base_url, api_key_override=api_key)


def _resolve_output_path(output_path: Optional[str], prefix: str, fmt: str) -> Path:
    if output_path and output_path.strip():
        target = Path(output_path).expanduser().resolve()
    else:
        out_dir = Path(
            os.getenv("TTS_OUTPUT_DIR", str(PROJECT_ROOT / "data" / "tmp" / "mcp_outputs"))
        ).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        target = out_dir / f"{prefix}_{ts}.{fmt}"
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _save_audio_result(
    resp: httpx.Response,
    output_path: Optional[str],
    prefix: str,
    fmt: str,
    return_base64: bool = False,
) -> Dict[str, Any]:
    resp.raise_for_status()
    target = _resolve_output_path(output_path, prefix=prefix, fmt=fmt)
    target.write_bytes(resp.content)
    result: Dict[str, Any] = {
        "saved_path": str(target),
        "bytes": len(resp.content),
        "format": fmt,
        "content_type": resp.headers.get("content-type"),
        "model": resp.headers.get("X-TTS-Model"),
        "model_repo": resp.headers.get("X-TTS-Model-Repo"),
        "mode": resp.headers.get("X-TTS-Mode"),
        "voice": resp.headers.get("X-TTS-Voice"),
        "sample_rate": resp.headers.get("X-TTS-Sample-Rate"),
        "chunks": resp.headers.get("X-TTS-Chunks"),
        "latency_ms": resp.headers.get("X-TTS-Latency-Ms"),
        "cfg_value": resp.headers.get("X-TTS-CFG-Value"),
        "inference_timesteps": resp.headers.get("X-TTS-Timesteps"),
        "seed": resp.headers.get("X-TTS-Seed"),
        "control": resp.headers.get("X-TTS-Control"),
        "audio_profile": resp.headers.get("X-TTS-Audio-Profile") or DEFAULT_AUDIO_PROFILE,
    }
    if return_base64:
        result["audio_base64"] = base64.b64encode(resp.content).decode("ascii")
    return result


mcp = _MCPServer(
    name="voxcpm2-tts-runtime",
    instructions=(
        "MCP wrapper for VoxCPM2-TTS Production API (`openbmb/VoxCPM2` — 2B tokenizer-free diffusion autoregressive TTS, "
        "30 languages including Indonesian & English with no language tag required, 48kHz studio-quality output).\n"
        "KEY CAPABILITIES:\n"
        "1. Dynamic Connection: Call `tts_configure(base_url, api_key)` anytime to update Colab ngrok URL/key without restarting.\n"
        "2. Official VoxCPM2 Defaults + Standardized Warm Audio Mastering (`audio_profile='warm'`): `cfg_value=2.0`, `inference_timesteps=10`, `normalize=False`, `retry_badcase=True`, native 48kHz output with automatic warm/adem frequency shaping (80Hz HPF, 200Hz warmth, 3.2kHz/6.5kHz de-harsh & de-ess, 13.5kHz smooth LPF, -18.5 dBFS active loudness, -1.5 dBFS soft limiter) applied consistently across every MCP synthesis call.\n"
        "3. Voice Design (`tts_voice_design` or `tts_synthesize(..., control=...)`): "
        "Create any voice purely from a natural-language `control` description (gender, age, tone, emotion, pace — e.g. 'A warm young woman, gentle and clear voice').\n"
        "4. Controllable Voice Cloning (`tts_voice_clone` with `voice_id` or `ref_audio_path`, NO transcript required): "
        "Clone any registered voice or audio clip while optionally passing `control` (e.g. 'slightly faster, cheerful tone') to steer emotion/style while preserving the speaker's timbre.\n"
        "5. Ultimate Cloning (`tts_voice_clone` with `prompt_text`): "
        "Supply reference audio + its exact transcript (`prompt_text`) for audio-continuation cloning with maximum vocal nuance fidelity.\n"
        "6. Voice Registration & Character Discovery: "
        "Register reusable `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a` samples via `tts_register_voice(name, ref_audio_path, description=...)` (auto-profiled if description omitted; optional `prompt_text`). "
        "ALWAYS call `tts_list_voices(query=...)` (or read `voices://catalog`) before choosing a voice so you match the user's desired character from its description."
    ),
)


@mcp.resource("voices://catalog")
def resource_voices_catalog() -> str:
    """Live catalog of all registered voices with their character descriptions."""
    data = tts_list_voices()
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.tool()
def tts_configure(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    save: bool = True,
    verify: bool = True,
) -> Dict[str, Any]:
    """
    Dynamically set or update the VoxCPM2-TTS server `base_url` and/or `api_key` at runtime
    without restarting Antigravity or editing `mcp_config.json`.
    """
    if not base_url and not api_key:
        raise ValueError("Provide at least one of 'base_url' or 'api_key'.")

    if base_url is not None:
        cleaned_url = _normalize_base_url(base_url)
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        _RUNTIME_CONFIG["base_url"] = cleaned_url

    if api_key is not None and api_key.strip():
        _RUNTIME_CONFIG["api_key"] = api_key.strip()

    resolved_url, resolved_key, _ = _resolve_connection()

    saved_path: Optional[str] = None
    if save:
        saved_path = str(_save_local_config(resolved_url, resolved_key))

    result: Dict[str, Any] = {
        "configured": True,
        "base_url": resolved_url,
        "api_key_set": bool(resolved_key),
        "api_key_masked": _mask_api_key(resolved_key),
        "saved_to": saved_path,
    }

    if verify:
        client, should_close, _ = _get_client(resolved_url, resolved_key or None)
        try:
            resp = client.get("/health")
            resp.raise_for_status()
            result["health"] = resp.json()
        finally:
            if should_close:
                client.close()

    return result


@mcp.tool()
def tts_get_config() -> Dict[str, Any]:
    """Show the currently active VoxCPM2-TTS `base_url` and masked `api_key` configuration."""
    cfg_path = _local_config_path()
    try:
        resolved_url, resolved_key, timeout = _resolve_connection()
        return {
            "configured": True,
            "base_url": resolved_url,
            "api_key_set": bool(resolved_key),
            "api_key_masked": _mask_api_key(resolved_key),
            "timeout_seconds": timeout,
            "local_config_path": str(cfg_path),
            "local_config_exists": cfg_path.exists(),
        }
    except RuntimeError as exc:
        return {
            "configured": False,
            "error": str(exc),
            "local_config_path": str(cfg_path),
            "local_config_exists": cfg_path.exists(),
        }


@mcp.tool()
def tts_health(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Check health, GPU status, Drive models directory, loaded VoxCPM2 status, and queue depth."""
    client, should_close, _ = _get_client(base_url, api_key)
    try:
        resp = client.get("/health")
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_list_models_and_speakers(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """List VoxCPM2 model defaults, 30 supported languages, built-in aliases, and registered cloned voices."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        r_models = client.get("/v1/models", headers=headers)
        r_models.raise_for_status()
        r_speakers = client.get("/v1/speakers", headers=headers)
        r_speakers.raise_for_status()
        return {
            "models": r_models.json().get("models", []),
            "speakers": r_speakers.json(),
        }
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_synthesize(
    text: str,
    voice: Optional[str] = None,
    control: Optional[str] = None,
    prompt_text: Optional[str] = None,
    cloning_mode: Literal["auto", "reference", "continuation", "ultimate"] = "auto",
    cfg_value: Optional[float] = None,
    inference_timesteps: Optional[int] = None,
    min_len: Optional[int] = None,
    max_len: Optional[int] = None,
    normalize: Optional[bool] = None,
    retry_badcase: Optional[bool] = None,
    seed: Optional[int] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    audio_profile: Literal["warm", "balanced", "raw"] = DEFAULT_AUDIO_PROFILE,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize 48kHz speech in any of VoxCPM2's 30 languages (including Indonesian & English).
    Uses official VoxCPM2 defaults (`cfg_value=2.0`, `inference_timesteps=10`, `normalize=False`, `retry_badcase=True`)
    and standardized `audio_profile='warm'` frequency/loudness mastering for a pleasant, soothing (adem) tone.
    Optionally specify a registered `voice` (ID or name like 'bram'/'cahaya') and/or `control` style instruction.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {
            "text": text,
            "cloning_mode": cloning_mode,
            "response_format": response_format,
            "speed": speed,
            "audio_profile": audio_profile,
        }
        if voice:
            payload["voice"] = voice
        if control:
            payload["control"] = control
        if prompt_text:
            payload["prompt_text"] = prompt_text
        if cfg_value is not None:
            payload["cfg_value"] = cfg_value
        if inference_timesteps is not None:
            payload["inference_timesteps"] = inference_timesteps
        if min_len is not None:
            payload["min_len"] = min_len
        if max_len is not None:
            payload["max_len"] = max_len
        if normalize is not None:
            payload["normalize"] = normalize
        if retry_badcase is not None:
            payload["retry_badcase"] = retry_badcase
        if seed is not None:
            payload["seed"] = seed

        resp = client.post("/v1/tts/synthesize", headers=headers, json=payload)
        return _save_audio_result(
            resp, output_path=output_path, prefix="voxcpm2_tts", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_voice_design(
    text: str,
    control: str,
    cfg_value: Optional[float] = None,
    inference_timesteps: Optional[int] = None,
    seed: Optional[int] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    audio_profile: Literal["warm", "balanced", "raw"] = DEFAULT_AUDIO_PROFILE,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    VoxCPM2 Voice Design: create a brand-new voice purely from a natural-language `control` description
    (e.g. 'A young woman, warm gentle voice, calm pace') with no reference audio needed.
    Applies standardized `audio_profile='warm'` frequency/loudness mastering by default.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {
            "text": text,
            "control": control,
            "response_format": response_format,
            "speed": speed,
            "audio_profile": audio_profile,
        }
        if cfg_value is not None:
            payload["cfg_value"] = cfg_value
        if inference_timesteps is not None:
            payload["inference_timesteps"] = inference_timesteps
        if seed is not None:
            payload["seed"] = seed

        resp = client.post("/v1/tts/voice-design", headers=headers, json=payload)
        return _save_audio_result(
            resp, output_path=output_path, prefix="voxcpm2_design", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_list_voices(
    query: Optional[str] = None,
    language: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    List all registered voice profiles with their character `description`, OR search/rank voices
    by bilingual ID/EN trait query (e.g. 'hangat tenang', 'suara berat', 'ceria muda', 'storyteller').
    ALWAYS call this tool before selecting a voice so you understand every voice's character!
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        params: Dict[str, str] = {}
        if query and query.strip():
            params["query"] = query.strip()
        if language and language.strip():
            params["language"] = language.strip()
        resp = client.get("/v1/voices", headers=headers, params=params)
        resp.raise_for_status()
        payload = resp.json()
        voices = payload.get("voices", [])
        summary_lines = []
        for v in voices:
            desc = v.get("description") or "(no description)"
            score_txt = f" [score={v['match_score']}]" if v.get("match_score") is not None else ""
            pt_flag = " [has prompt_text]" if v.get("prompt_text") else ""
            summary_lines.append(
                f"- {v.get('name')} ({v.get('voice_id')}, lang={v.get('language')}, {v.get('duration_seconds')}s){pt_flag}{score_txt}: {desc}"
            )
        payload["character_summary"] = "\n".join(summary_lines)
        return payload
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_register_voice(
    name: str,
    ref_audio_path: Optional[str] = None,
    ref_audio_url: Optional[str] = None,
    language: str = "id",
    description: Optional[str] = None,
    prompt_text: Optional[str] = None,
    default_cfg_value: float = 2.0,
    default_inference_timesteps: int = 10,
    default_control: Optional[str] = None,
    auto_describe: bool = True,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Register a reusable cloned voice profile from a local `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a` file
    via `ref_audio_path`, OR a public HTTP(S) `ref_audio_url` (no transcript needed; optionally supply
    `prompt_text` to enable VoxCPM2 Ultimate Cloning).
    If `description` is omitted and `auto_describe=True`, acoustic timbre is automatically profiled.
    """
    if bool(ref_audio_path) == bool(ref_audio_url):
        raise ValueError("Provide exactly one of 'ref_audio_path' or 'ref_audio_url'.")

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        if ref_audio_path:
            audio_file = Path(ref_audio_path).expanduser().resolve()
            if not audio_file.exists():
                raise FileNotFoundError(f"Reference audio file not found: {audio_file}")
            data: Dict[str, str] = {
                "name": name,
                "language": language,
                "default_cfg_value": str(default_cfg_value),
                "default_inference_timesteps": str(default_inference_timesteps),
                "auto_describe": "true" if auto_describe else "false",
            }
            if description and description.strip():
                data["description"] = description.strip()
            if prompt_text and prompt_text.strip():
                data["prompt_text"] = prompt_text.strip()
            if default_control and default_control.strip():
                data["default_control"] = default_control.strip()
            with open(audio_file, "rb") as fh:
                resp = client.post(
                    "/v1/voices",
                    headers=headers,
                    data=data,
                    files={"ref_audio": (audio_file.name, fh, "application/octet-stream")},
                )
        else:
            assert ref_audio_url is not None
            payload: Dict[str, Any] = {
                "name": name,
                "language": language,
                "default_cfg_value": default_cfg_value,
                "default_inference_timesteps": default_inference_timesteps,
                "auto_describe": auto_describe,
                "ref_audio_url": ref_audio_url,
            }
            if description and description.strip():
                payload["description"] = description.strip()
            if prompt_text and prompt_text.strip():
                payload["prompt_text"] = prompt_text.strip()
            if default_control and default_control.strip():
                payload["default_control"] = default_control.strip()
            resp = client.post("/v1/voices/json", headers=headers, json=payload)

        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_update_voice(
    voice_id: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    language: Optional[str] = None,
    prompt_text: Optional[str] = None,
    default_cfg_value: Optional[float] = None,
    default_inference_timesteps: Optional[int] = None,
    default_control: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Update a registered voice profile's `name`, `description`, `language`, `prompt_text`,
    or VoxCPM2 defaults (`default_cfg_value`, `default_inference_timesteps`, `default_control`).
    Accepts either `voice_id` or voice name (e.g. 'bram').
    """
    payload: Dict[str, Any] = {}
    if name is not None:
        payload["name"] = name
    if description is not None:
        payload["description"] = description
    if language is not None:
        payload["language"] = language
    if prompt_text is not None:
        payload["prompt_text"] = prompt_text
    if default_cfg_value is not None:
        payload["default_cfg_value"] = default_cfg_value
    if default_inference_timesteps is not None:
        payload["default_inference_timesteps"] = default_inference_timesteps
    if default_control is not None:
        payload["default_control"] = default_control
    if not payload:
        raise ValueError(
            "Provide at least one field to update (name, description, language, prompt_text, "
            "default_cfg_value, default_inference_timesteps, default_control)."
        )

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        resp = client.patch(f"/v1/voices/{voice_id}", headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_voice_clone(
    text: str,
    voice_id: Optional[str] = None,
    ref_audio_path: Optional[str] = None,
    control: Optional[str] = None,
    prompt_text: Optional[str] = None,
    cloning_mode: Literal["auto", "reference", "continuation", "ultimate"] = "auto",
    cfg_value: Optional[float] = None,
    inference_timesteps: Optional[int] = None,
    min_len: Optional[int] = None,
    max_len: Optional[int] = None,
    normalize: Optional[bool] = None,
    retry_badcase: Optional[bool] = None,
    seed: Optional[int] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    audio_profile: Literal["warm", "balanced", "raw"] = DEFAULT_AUDIO_PROFILE,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize 48kHz speech using VoxCPM2 Controllable Cloning or Ultimate Cloning.
    Provide EITHER `voice_id` (registered ID or voice name e.g. 'bram', 'cahaya') OR `ref_audio_path` (one-shot local audio file).
    - Controllable Cloning (default when no `prompt_text`): preserves voice timbre and accepts optional `control` (e.g. 'slightly faster, cheerful tone').
    - Ultimate Cloning: supply `prompt_text` (exact transcript of reference audio) for maximum vocal nuance fidelity.
    - Applies standardized `audio_profile='warm'` frequency/loudness mastering by default.
    """
    if bool(voice_id) == bool(ref_audio_path):
        raise ValueError("Provide exactly one of 'voice_id' or 'ref_audio_path'.")

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        if voice_id:
            payload: Dict[str, Any] = {
                "text": text,
                "voice_id": voice_id,
                "cloning_mode": cloning_mode,
                "response_format": response_format,
                "speed": speed,
                "audio_profile": audio_profile,
            }
            if control:
                payload["control"] = control
            if prompt_text:
                payload["prompt_text"] = prompt_text
            if cfg_value is not None:
                payload["cfg_value"] = cfg_value
            if inference_timesteps is not None:
                payload["inference_timesteps"] = inference_timesteps
            if min_len is not None:
                payload["min_len"] = min_len
            if max_len is not None:
                payload["max_len"] = max_len
            if normalize is not None:
                payload["normalize"] = normalize
            if retry_badcase is not None:
                payload["retry_badcase"] = retry_badcase
            if seed is not None:
                payload["seed"] = seed
            resp = client.post("/v1/tts/voice-clone", headers=headers, json=payload)
        else:
            assert ref_audio_path is not None
            audio_file = Path(ref_audio_path).expanduser().resolve()
            if not audio_file.exists():
                raise FileNotFoundError(f"Reference audio file not found: {audio_file}")
            form: Dict[str, str] = {
                "text": text,
                "cloning_mode": cloning_mode,
                "response_format": response_format,
                "speed": str(speed),
                "audio_profile": audio_profile,
            }
            if control:
                form["control"] = control
            if prompt_text:
                form["prompt_text"] = prompt_text
            if cfg_value is not None:
                form["cfg_value"] = str(cfg_value)
            if inference_timesteps is not None:
                form["inference_timesteps"] = str(inference_timesteps)
            if min_len is not None:
                form["min_len"] = str(min_len)
            if max_len is not None:
                form["max_len"] = str(max_len)
            if normalize is not None:
                form["normalize"] = "true" if normalize else "false"
            if retry_badcase is not None:
                form["retry_badcase"] = "true" if retry_badcase else "false"
            if seed is not None:
                form["seed"] = str(seed)
            with open(audio_file, "rb") as fh:
                resp = client.post(
                    "/v1/tts/voice-clone/upload",
                    headers=headers,
                    data=form,
                    files={"ref_audio": (audio_file.name, fh, "application/octet-stream")},
                )

        return _save_audio_result(
            resp, output_path=output_path, prefix="voxcpm2_clone", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_delete_voice(
    voice_id: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete a registered voice profile by `voice_id` or voice name."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        resp = client.delete(f"/v1/voices/{voice_id}", headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VoxCPM2-TTS MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=os.getenv("MCP_TRANSPORT", "stdio"),
    )
    parser.add_argument("--host", default=os.getenv("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MCP_PORT", "8001")))
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        try:
            mcp.settings.host = args.host
            mcp.settings.port = args.port
        except Exception:
            pass
        mcp.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
