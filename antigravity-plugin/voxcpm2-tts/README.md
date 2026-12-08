# Antigravity Local Plugin: `voxcpm2-tts`

Bundel lengkap **MCP Server + Skill** untuk menghubungkan Antigravity lokal di laptop Anda ke server GPU **VoxCPM2** (`openbmb/VoxCPM2`) di Google Colab — mendukung output 48kHz asli di 30 bahasa (termasuk Bahasa Indonesia & Inggris), **Voice Design**, **Controllable Voice Cloning**, **Ultimate Cloning**, registrasi & pencarian karakter suara (`tts_register_voice`, `tts_list_voices`, `tts_update_voice`, resource `voices://catalog`), serta pembaruan `BASE_URL` (ngrok) & `API_KEY` dinamis langsung dari chat tanpa restart Antigravity.

## Cara Pasang di Laptop Lokal (3 Langkah)

1. **Salin folder `voxcpm2-tts` ini** ke direktori plugin global Antigravity:
   - **macOS / Linux**: `~/.gemini/config/plugins/voxcpm2-tts/`
   - **Windows**: `%USERPROFILE%\.gemini\config\plugins\voxcpm2-tts\`

2. **Install dependensi ringan MCP** (tanpa PyTorch/GPU):
   ```bash
   pip install -r mcp_server/requirements.txt
   ```

3. **Atur path `server.py` di `mcp_config.json`**:
   - Ganti `args[0]` dengan path absolut ke `mcp_server/server.py` di laptop Anda.
   - `TTS_BASE_URL` dan `TTS_API_KEY` boleh dibiarkan kosong `""` lalu di-set dinamis lewat chat menggunakan `tts_configure`!
   - Reload/restart Antigravity sekali saja agar plugin terdeteksi.

## Cara Update `BASE_URL` & `API_KEY` dari Chat

> *"Set VoxCPM2 TTS ke `https://xxxx.ngrok-free.app` dengan API key `vcpm_live_...`, lalu buatkan audio dengan suara bram: Halo semuanya!"*

Agent otomatis memanggil `tts_configure`, memverifikasi `/health`, dan menyimpan konfigurasi ke `~/.config/voxcpm2-tts-mcp/connection.json`.
