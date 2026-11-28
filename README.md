# Voice Studio

**Offline AI voice studio — text-to-speech, dialogue, audiobooks and sound design with zero cloud, zero API keys and zero internet at runtime.**

Piper neural voices and Windows SAPI5 run locally, and all post-processing (pitch, effects, background music, normalization, MP3/OGG export, SRT captions) is pure NumPy — no FFmpeg, no external binaries.

![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![License](https://img.shields.io/badge/license-MIT-green)
![Offline](https://img.shields.io/badge/network-not%20required-brightgreen)

---

## Features

- **Two TTS engines** — Piper neural voices (fast, natural) and Windows SAPI5 built-ins.
- **Single-clip generation** with speed, volume, pitch and studio FX (reverb, radio, phone, robot).
- **Dialogue mode** — multiple speakers, per-line voice and speed, automatic gaps.
- **Audiobook mode** — split by chapter or paragraph and download a ZIP of `.wav` + `.srt` per part.
- **Sound design** — procedural ambient beds (rain, coffee shop, lo-fi pad), custom WAV upload, and speech-activated ducking.
- **Captions included** — every clip gets an `.srt` file and a caption JSON with timings.
- **Pronunciation dictionary** — replace words before synthesis (`API` → `A P I`).
- **Inline pauses** — write `[pause 1.5]` anywhere to insert silence.
- **Document import** — drop in `.txt`, `.md`, `.csv`, `.srt` or `.docx`.
- **Export** — WAV, MP3 or OGG; per-clip download or inline playback.
- **Polished UI** — single-file frontend with three themes, waveform player, history and autosaved drafts.

## Requirements

- **Python 3.10+** (64-bit)
- **Windows** for SAPI5 voices; Piper works on any OS
- ~250 MB of disk for the default voice models
- No internet connection needed after setup

## Quick start

```bash
git clone https://github.com/<your-username>/offline-voice-studio.git
cd offline-voice-studio

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python scripts/download_models.py     # fetches the Piper voices into ./models
python -m uvicorn main:app --port 8000
```

Open <http://127.0.0.1:8000>. On Windows you can also just double-click **`start.bat`**, which uses `.venv` if it exists.

## Voice models

Models are large, so they are **not committed** to this repo. `scripts/download_models.py` fetches them from the public [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) repository:

| Voice | Language | Notes |
| --- | --- | --- |
| `en_US-lessac-medium` | English (US) | Default, clear female-ish voice |
| `en_US-ryan-medium` | English (US) | Male voice |
| `en_GB-alan-medium` | English (UK) | British male voice |
| `hi_IN-pratham-medium` | Hindi | Male voice |

```bash
python scripts/download_models.py --list
python scripts/download_models.py --voice en_GB-alan-medium
```

Any other Piper `*.onnx` + `*.onnx.json` pair dropped into `models/` shows up in the voice picker automatically.

## Using the studio

| Tab | What it does |
| --- | --- |
| **Single** | One block of text → one clip. Pick voice, speed, volume, pitch, FX, BGM. |
| **Dialogue** | Add speaker rows, each with its own voice; set the gap between lines. |
| **Batch** | Paste a book or script, split by chapters/paragraphs, get a ZIP. |
| **Dictionary** | Find-and-replace pronunciations applied before synthesis. |
| **History** | Replay, download or delete recent clips. |

Handy extras: `Ctrl+Enter` generates, `Space` toggles playback, `Ctrl+Z` restores text, and drafts survive a reload via `localStorage`.

## API

All endpoints are local JSON/form endpoints.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/status` | Engine and voice counts |
| `GET` | `/voices` | Available Piper + SAPI5 voices |
| `POST` | `/generate` | Synthesize text → WAV (headers carry clip id/duration) |
| `POST` | `/dialogue` | Multi-speaker synthesis |
| `POST` | `/batch` | Chapter/paragraph split → ZIP of WAV + SRT |
| `POST` | `/preview` | Short sample of a voice, not saved to history |
| `GET` | `/dictionary`, `POST /dictionary` | Read / replace pronunciation entries |
| `GET` | `/bgm`, `POST /bgm`, `DELETE /bgm/{name}` | List / upload / delete background tracks |
| `POST` | `/bgm/generate` | Generate an ambient bed (`rain`, `coffee`, `lofi`) |
| `POST` | `/extract-text` | Extract text from `.txt`, `.md`, `.csv`, `.srt`, `.docx` |
| `GET` | `/history` | Recent clips |
| `GET` | `/clips/{id}/audio?format=wav\|mp3\|ogg` | Clip audio (add `&download=true`) |
| `GET` | `/clips/{id}/srt`, `/clips/{id}/captions` | Subtitles / caption JSON |
| `DELETE` | `/clips/{id}` | Delete a clip and its files |

Example:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello from an offline studio. [pause 1] No cloud needed.","voice":"en_US-lessac-medium","fx":"reverb"}' \
  --output hello.wav
```

## Project structure

```
voice-studio/
├── main.py                  FastAPI app: routes, engines, history, captions
├── audio_fx.py              NumPy DSP: resampling, pitch, FX, mixing, encoders
├── index.html               Entire frontend (UI, CSS, JS)
├── requirements.txt
├── start.bat                Windows launcher
├── scripts/
│   └── download_models.py   Fetches Piper voices into ./models
├── models/                  Piper .onnx voices (downloaded, git-ignored)
├── bgm/                     Ambient loops shipped with the app
├── output/                  Generated clips + history (git-ignored)
└── static/                  Optional static assets (served at /static)
```

## How it works

1. The text is passed through the pronunciation dictionary and split on `[pause N]` markers.
2. Each sentence is synthesized by Piper or SAPI5, then resampled to 22.05 kHz.
3. Post-processing runs in order: pitch shift → voice FX → normalization/fades → BGM mix with ducking.
4. The WAV is saved to `output/` and timed segments are written as `.srt` and `.captions.json`.

## Troubleshooting

- **No Piper voices listed** — run `python scripts/download_models.py`; the `models/` folder must contain both `.onnx` and `.onnx.json`.
- **SAPI5 voices are empty** — SAPI5 is Windows-only; the app still works with Piper elsewhere.
- **`No module named 'numpy'`** — activate the virtualenv before starting, and reinstall with `pip install -r requirements.txt`.
- **Port 8000 is busy** — `python -m uvicorn main:app --port 8010`.
- **Slow first generation** — the first call loads the model into memory; later calls reuse it.
- **Very long text** — `/generate` accepts up to 25,000 characters per request; use Batch mode for books.

## License

MIT — see [LICENSE](LICENSE). Voice models are distributed by the Piper project under their own model licenses.
