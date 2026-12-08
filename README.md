# VoxCPM2-TTS Production Runtime (`voxcpm2-tts-mcp`)

Production-ready **VoxCPM2** ([`OpenBMB/VoxCPM`](https://github.com/OpenBMB/VoxCPM) / [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)) HTTP API & **MCP Server** dengan **pengaturan default asli VoxCPM2** (48kHz native audio output, 30 bahasa termasuk Bahasa Indonesia & Inggris tanpa perlu tag bahasa, Voice Design, Controllable Voice Cloning, dan Ultimate Cloning), didesain khusus agar berjalan mulus di **Google Colab** dengan penyimpanan model permanen di Google Drive (`/content/drive/MyDrive/voxcpm2-tts-mcp/models/voxcpm2/`).

---

## Pengaturan Default Asli VoxCPM2

| Parameter | Default Asli | Keterangan |
|---|---|---|
| `model_id` | `openbmb/VoxCPM2` | 2B tokenizer-free diffusion autoregressive TTS (MiniCPM-4 backbone) |
| `sample_rate` | `48000` Hz | Output studio 48kHz asli dari AudioVAE V2 |
| `audio_profile` | `warm` | Standarisasi frekuensi adem & nyaman didengar (80Hz HPF, +1.8dB @ 200Hz, -2.2dB @ 3.2kHz, -2.8dB @ 6.5kHz, -2.5dB shelf @ 8.5kHz, 13.5kHz LPF, -18.5 dBFS RMS, soft-knee limiter -1.5 dBFS; opsi: `warm`, `balanced`, `raw`) |
| `normalize_id_numbers` | `True` | Normalisasi otomatis angka, mata uang (`Rp 150.000`, `Rp 1,5jt`, `$19.99`), tanggal (`17/08/2026`), jam (`08:30 WIB`), persen (`12,5%`), suhu (`36,5°C`), nomor HP (`0812-3456-7890`), ordinal (`ke-2`), dan satuan (`48kHz`, `16 GB`) ke pelafalan Bahasa Indonesia alami (teks bahasa Inggris/CJK dibiarkan utuh) |
| `cfg_value` | `2.0` | Classifier-Free Guidance scale (rekomendasi `1.0–3.0`) |
| `inference_timesteps` | `10` | Jumlah langkah difusi CFM (rekomendasi `4–30`) |
| `min_len` / `max_len` | `2` / `4096` | Batas panjang token audio |
| `normalize` | `False` | Normalisasi teks bawaan VoxCPM2 (off by default) |
| `load_denoiser` / `denoise` | `False` | Mengikuti Quick Start resmi `VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)` |
| `retry_badcase` | `True` (`max_times=3`, `ratio=6.0`) | Auto-retry otomatis jika rasio durasi audio/teks anomali |

---

## Fitur Utama

1. **30-Language Multilingual Native (48kHz)**: Langsung kirim teks Bahasa Indonesia, Inggris, Jepang, Mandarin, Arab, Melayu, Korea, Prancis, dll. tanpa perlu parameter bahasa.
2. **Voice Design (Text-Only)**: Buat suara baru dari deskripsi bahasa natural (`control="A young woman, warm and gentle voice"`) lewat `POST /v1/tts/voice-design` atau MCP `tts_voice_design`.
3. **Controllable Voice Cloning (Tanpa Transkrip + Style Control)**: Kloning suara dari profil tersimpan (`voice_id` / nama seperti `bram`, `cahaya`, `ahmad` — 22 profil suara sudah disalin dari `chatterbox-tts-mcp/data/voices`) atau file audio one-shot, sekaligus dapat mengarahkan gaya/emosi lewat parameter `control`!
4. **Ultimate Cloning (Reference Audio + Transkrip `prompt_text`)**: Sertakan `prompt_text` (baik saat registrasi suara maupun per-request) untuk *audio-continuation cloning* dengan fidelitas maksimal.
5. **Registrasi & Pencarian Karakter Suara (`/v1/voices`)**: Upload `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a`, auto-profiling deskripsi akustik jika `description` kosong, pencarian bilingual ID/EN (`GET /v1/voices?query=hangat+tenang`), serta **in-memory `prompt_cache` caching** per `voice_id` sehingga pemanggilan berulang jauh lebih cepat.
6. **Penyimpanan Model Permanen di Google Drive (`models/voxcpm2/`)**: Semua bobot (`model.safetensors`, `audiovae.pth`, tokenizer & config, ~4.7 GB) disimpan sebagai file datar nyata dengan `HF_HUB_DISABLE_XET=1` (aman dari bug symlink Drive FUSE).
7. **Integrasi Otomatis Colab Secrets**: Memuat `GITHUB_AUTHTOKEN`, `HF_TOKEN`, `NGROK_AUTHTOKEN`, dan `NGROK_DOMAIN` langsung dari `google.colab.userdata`.
8. **OpenAI SDK Drop-in Compatible**: Endpoint `POST /v1/audio/speech` kompatibel langsung dengan `openai.OpenAI` (termasuk `instructions` -> `control`).

---

## Cara Cepat Menjalankan di Google Colab

### Opsi A — Menggunakan Notebook `voxcpm2_colab_launcher.ipynb` / `colab_launcher.ipynb`
1. Pilih **Runtime -> Change runtime type -> GPU (T4 / L4 / A100)** (VoxCPM2 2B membutuhkan ~8 GB VRAM; T4 16GB / L4 24GB / A100 40GB sangat nyaman!).
2. Pastikan 4 Colab Secrets sudah diisi & aktif untuk notebook:
   - `GITHUB_AUTHTOKEN`
   - `HF_TOKEN`
   - `NGROK_AUTHTOKEN`
   - `NGROK_DOMAIN`
3. Jalankan cell secara berurutan (**Runtime -> Run all**).
4. Salin **`PUBLIC API URL`** dan **`API KEY`** dari output launcher.

### Opsi B — Via Terminal Colab
```bash
cd /content/drive/MyDrive/voxcpm2-tts-mcp
bash scripts/setup_colab.sh
python3 scripts/colab_launch.py --tunnel ngrok
```

---

## Contoh Pemakaian API

### 1. Default VoxCPM2 TTS (48kHz)
```bash
curl -X POST "${API_URL}/v1/tts/synthesize" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Halo semuanya, selamat datang di VoxCPM2 dengan kualitas audio 48 kilohertz.",
    "response_format": "wav"
  }' \
  --output voxcpm2_default.wav
```

### 2. Voice Design (Tanpa Audio Referensi)
```bash
curl -X POST "${API_URL}/v1/tts/voice-design" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Halo semuanya, selamat datang di layanan suara AI berbasis VoxCPM2!",
    "control": "A young Indonesian woman, warm, gentle, and clear voice",
    "seed": 42,
    "response_format": "wav"
  }' \
  --output voice_design.wav
```

### 3. Registrasi Profil Suara & Controllable Voice Cloning
```bash
# Daftar suara sekali (tanpa transkrip, atau tambah -F "prompt_text=..." untuk Ultimate Cloning)
VOICE_ID=$(curl -s -X POST "${API_URL}/v1/voices" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "name=Suara Narator" \
  -F "language=id" \
  -F "description=Pria dewasa, suara hangat, tenang, jelas" \
  -F "ref_audio=@suara_referensi.wav" | python3 -c "import sys,json; print(json.load(sys.stdin)['voice_id'])")

# Sintesis berkali-kali memakai voice_id (atau pakai salah satu dari 22 suara bawaan seperti 'bram', 'cahaya', 'ahmad')
curl -X POST "${API_URL}/v1/tts/voice-clone" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d "{
    \"text\": \"Selamat datang! Suara ini dihasilkan oleh VoxCPM2 dari profil kloning tersimpan.\",
    \"voice_id\": \"${VOICE_ID}\",
    \"control\": \"slightly faster, warm and cheerful tone\",
    \"response_format\": \"wav\"
  }" \
  --output clone_profile.wav
```

### 4. OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(base_url=f"{API_URL}/v1", api_key=API_KEY)

with client.audio.speech.with_streaming_response.create(
    model="voxcpm2",
    voice="bram",
    input="Halo dunia, ini VoxCPM2 lewat OpenAI SDK!",
    response_format="mp3",
) as resp:
    resp.stream_to_file("voxcpm2_openai.mp3")
```

---

## Integrasi MCP Server (Antigravity / Claude Desktop / Cursor)

```bash
pip install -r mcp_server/requirements.txt
```

Gunakan bundel plugin siap pakai di `antigravity-plugin/voxcpm2-tts/` atau salin `data/secrets/mcp_client_config.json`.

Tools MCP tersedia:
- `tts_configure`, `tts_get_config` — update dinamis `BASE_URL` & `API_KEY` tanpa restart IDE
- `tts_health`, `tts_list_models_and_speakers`
- `tts_synthesize` — sintesis 48kHz VoxCPM2 (TTS default, Voice Design via `control`, atau registered `voice`)
- `tts_voice_design` — membuat suara baru murni dari deskripsi teks (`control`)
- `tts_register_voice`, `tts_list_voices`, `tts_update_voice`, `tts_voice_clone`, `tts_delete_voice` — registrasi `.wav`, pencarian karakter suara bilingual ID/EN (`query`), Controllable Cloning & Ultimate Cloning (plus MCP resource `voices://catalog`)

---

## Testing & Docker

```bash
# Unit & integration tests (mock backend, < 3 detik)
pytest -v tests/

# Live smoke test ke server aktif
python3 scripts/smoke_test.py

# Docker GPU deployment
docker build -t voxcpm2-tts-mcp .
docker run --gpus all -p 8000:8000 --env-file .env \
  -v $(pwd)/models:/app/models -v $(pwd)/data:/app/data voxcpm2-tts-mcp
```

---

## Lisensi

Proyek ini dirilis di bawah lisensi **Apache License 2.0**. Lihat file [LICENSE](LICENSE) untuk detail lengkap.
