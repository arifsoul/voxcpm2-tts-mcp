---
name: voxcpm2-tts
description: >-
  Generate 48kHz studio-quality multilingual speech across 30 languages (including Indonesian
  and English with no language tag needed) using OpenBMB/VoxCPM2 (`openbmb/VoxCPM2`),
  create custom voices via natural-language Voice Design, register & discover cloned voice
  profiles (`tts_register_voice`, `tts_list_voices`, `tts_update_voice`), and run
  Controllable Voice Cloning (no transcript required + style control) or Ultimate Cloning
  (audio + transcript). Supports dynamic ngrok `BASE_URL` and `API_KEY` updates at runtime.
---

# VoxCPM2-TTS Audio Generation, Voice Design & Voice Cloning Workflow

Use the `voxcpm2-tts` MCP tools to synthesize 48kHz speech on the remote Colab GPU server (`openbmb/VoxCPM2`) with official VoxCPM2 defaults (`cfg_value=2.0`, `inference_timesteps=10`, `normalize=False`, `retry_badcase=True`) while saving output audio locally.

## Dynamic Connection (ngrok & Ephemeral Colab Runtime)

1. **When the user provides a `BASE_URL` and/or `API_KEY` in chat**:
   - Call `tts_configure(base_url=..., api_key=...)` **first** before running synthesis tools.
   - `tts_configure` normalizes the URL, saves it to `~/.config/voxcpm2-tts-mcp/connection.json`, preserves existing `api_key` if omitted, and verifies `/health`.
2. **When a tool fails due to Colab sleep / new ngrok URL / missing config**:
   - Do **NOT** ask the user to edit `mcp_config.json` or restart Antigravity.
   - Ask the user for the latest `BASE_URL` (and `API_KEY` if rotated) from `voxcpm2_colab_launcher.ipynb`, call `tts_configure(...)`, and retry immediately.

## Tool Selection

| Need | MCP Tool | Key Arguments |
|---|---|---|
| Set / update dynamic URL & key | `tts_configure` | `base_url`, `api_key` *(optional if unchanged)* |
| Inspect active URL & key | `tts_get_config` | *(none)* |
| Check server / GPU / Drive models | `tts_health` | *(optional `base_url`, `api_key`)* |
| List VoxCPM2 defaults & languages | `tts_list_models_and_speakers` | *(optional `base_url`, `api_key`)* |
| List / search voices by character | `tts_list_voices` | `query` *(optional bilingual ID/EN trait search e.g. `'hangat tenang'`, `'berat'`, `'ceria muda'`, `'storyteller'`)*, `language` *(optional)* |
| Unified 48kHz TTS / Voice Design | `tts_synthesize` | `text`, `voice` *(optional)*, `control` *(optional)*, `cfg_value` *(default 2.0)*, `inference_timesteps` *(default 10)*, `seed`, `response_format`, `speed`, `output_path` |
| Dedicated Voice Design (text-only) | `tts_voice_design` | `text`, `control` *(natural-language voice description)*, `cfg_value`, `inference_timesteps`, `seed`, `response_format`, `output_path` |
| Register reusable `.wav` sample voice | `tts_register_voice` | `name`, `ref_audio_path` *(5-15s `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a`)* or `ref_audio_url`, `description` *(auto-profiled if omitted)*, `prompt_text` *(optional transcript for Ultimate Cloning)*, `language`, `auto_describe=True` |
| Update voice metadata / transcript | `tts_update_voice` | `voice_id` *(ID or name)*, `description`, `name`, `language`, `prompt_text`, `default_cfg_value`, `default_inference_timesteps`, `default_control` |
| Controllable or Ultimate Voice Cloning | `tts_voice_clone` | `text` + **either** `voice_id` *(ID or name like `'bram'`, `'cahaya'`)* **or** `ref_audio_path`, plus optional `control` *(style steering)* or `prompt_text` *(Ultimate Cloning)*, `cloning_mode` (`auto`/`reference`/`continuation`/`ultimate`), `cfg_value`, `inference_timesteps`, `seed` |
| Delete saved voice profile | `tts_delete_voice` | `voice_id` |

## Voice Registration & Character Discovery Workflow

1. **Before picking a cloned voice**, ALWAYS call `tts_list_voices(query=...)` (or read resource `voices://catalog`) to inspect every registered voice's `description` and match the requested character.
2. **When registering a voice sample**, call `tts_register_voice(name=..., ref_audio_path=..., description=...)`.
   - For **Controllable Cloning** (no transcript needed, supports `control` emotion/pace steering): leave `prompt_text` empty.
   - For **Ultimate Cloning** (reproduces exact vocal nuance/rhythm via continuation): also pass `prompt_text` (exact transcript of the clip).
3. **Rule on `control` vs `prompt_text`**: In VoxCPM2, `control` works with Voice Design and Controllable Cloning (`cloning_mode="reference"`), while `prompt_text` is used for Ultimate/Continuation Cloning without `control`. When `cloning_mode="auto"`, supplying `control` automatically uses Controllable Cloning (`reference`).
