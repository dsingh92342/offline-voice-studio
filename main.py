"""
Offline Voice Studio - FastAPI backend (100% local, zero internet required)
"""

import asyncio
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
import wave
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from piper import PiperVoice
from piper.config import SynthesisConfig
from pydantic import BaseModel

import audio_fx

try:  # SAPI5 is Windows-only; the rest of the app works without it
    import pyttsx3
except Exception:  # pragma: no cover - optional dependency
    pyttsx3 = None

app = FastAPI(title="Offline Voice Studio", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
BGM_DIR = BASE_DIR / "bgm"
STATIC_DIR = BASE_DIR / "static"
HISTORY_FILE = OUTPUT_DIR / "history.json"
DICT_FILE = OUTPUT_DIR / "dictionary.json"

for d in (MODELS_DIR, OUTPUT_DIR, BGM_DIR, STATIC_DIR):
    d.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_piper_cache: dict[str, PiperVoice] = {}
_piper_lock = threading.Lock()
_sapi_lock = threading.Lock()
_history_lock = threading.Lock()

PAUSE_PATTERN = re.compile(r"\[pause\s+(\d+(?:\.\d+)?)s?\]", re.IGNORECASE)


# ── Models ────────────────────────────────────────────────────────────────────

class TTSRequest(BaseModel):
    text: str
    engine: Literal["piper", "sapi5"] = "piper"
    voice: str = "en_US-lessac-medium"
    speed: float = 1.0
    volume: float = 1.0
    pitch: float = 0.0
    fx: Literal["none", "reverb", "radio", "phone", "robot"] = "none"
    normalize: bool = True
    bgm_name: Optional[str] = None
    bgm_volume: float = 0.25
    bgm_ducking: bool = True


class DialogueLine(BaseModel):
    speaker: str
    text: str
    engine: Literal["piper", "sapi5"] = "piper"
    voice: str = "en_US-lessac-medium"
    speed: float = 1.0
    volume: float = 1.0


class DialogueRequest(BaseModel):
    lines: list[DialogueLine]
    gap_seconds: float = 0.35
    pitch: float = 0.0
    fx: Literal["none", "reverb", "radio", "phone", "robot"] = "none"
    normalize: bool = True
    bgm_name: Optional[str] = None
    bgm_volume: float = 0.25
    bgm_ducking: bool = True


class BatchRequest(BaseModel):
    text: str
    engine: Literal["piper", "sapi5"] = "piper"
    voice: str = "en_US-lessac-medium"
    speed: float = 1.0
    volume: float = 1.0
    pitch: float = 0.0
    fx: Literal["none", "reverb", "radio", "phone", "robot"] = "none"
    normalize: bool = True
    split_mode: Literal["chapters", "paragraphs"] = "chapters"


class DictionaryPayload(BaseModel):
    entries: dict[str, str]


class PreviewRequest(BaseModel):
    engine: Literal["piper", "sapi5"] = "piper"
    voice: str = "en_US-lessac-medium"


class AmbientRequest(BaseModel):
    preset: Literal["rain", "coffee", "lofi"] = "rain"


# ── Storage Helpers ───────────────────────────────────────────────────────────

def _load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_history(items: list[dict]) -> None:
    HISTORY_FILE.write_text(json.dumps(items[:50], indent=2), encoding="utf-8")


def _load_dictionary() -> dict[str, str]:
    if not DICT_FILE.exists():
        return {"API": "A P I", "Dr.": "Doctor"}
    try:
        return json.loads(DICT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _apply_dictionary(text: str) -> str:
    entries = _load_dictionary()
    for word, replacement in entries.items():
        w = word.strip()
        if not w:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(w) + r"(?!\w)")
        text = pattern.sub(replacement, text)
    return text


def _format_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _build_srt(segments: list[tuple[float, float, str]]) -> str:
    blocks = []
    for idx, (start, end, text) in enumerate(segments, start=1):
        clean = text.strip()
        if not clean:
            continue
        blocks.append(f"{idx}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{clean}\n")
    return "\n".join(blocks)


def _record_clip(
    clip_id: str, title: str, engine: str, voice: str, duration: float, segments: list[tuple[float, float, str]]
) -> dict:
    srt = _build_srt(segments)
    (OUTPUT_DIR / f"{clip_id}.srt").write_text(srt, encoding="utf-8")
    captions = [{"start": round(s, 3), "end": round(e, 3), "text": t} for s, e, t in segments]
    (OUTPUT_DIR / f"{clip_id}.captions.json").write_text(json.dumps(captions), encoding="utf-8")

    entry = {
        "id": clip_id,
        "title": title[:80] + ("…" if len(title) > 80 else ""),
        "engine": engine,
        "voice": voice,
        "duration": round(duration, 2),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with _history_lock:
        items = _load_history()
        items.insert(0, entry)
        _save_history(items)
    return entry


# ── TTS Engines ───────────────────────────────────────────────────────────────

def _get_piper_models() -> list[dict]:
    models = []
    for onnx_path in sorted(MODELS_DIR.glob("*.onnx")):
        stem = onnx_path.stem
        json_path = onnx_path.with_suffix(".onnx.json")
        lang = "en-US"
        if json_path.exists():
            try:
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                lang = meta.get("language", {}).get("code", stem.split("-")[0])
            except Exception:
                pass
        parts = stem.split("-")
        display = parts[1].capitalize() if len(parts) >= 2 else stem
        quality = parts[2] if len(parts) >= 3 else "neural"
        models.append({
            "id": stem,
            "name": stem,
            "display": f"{display} [{lang}] ({quality}) — Neural AI",
            "language": lang.replace("_", "-"),
            "engine": "piper",
        })
    return models


def _get_piper_voice(model_name: str) -> PiperVoice:
    onnx_path = MODELS_DIR / f"{model_name}.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"Piper model '{model_name}' not found in {MODELS_DIR}")
    with _piper_lock:
        if model_name not in _piper_cache:
            _piper_cache[model_name] = PiperVoice.load(str(onnx_path))
        return _piper_cache[model_name]


def _synth_piper(text: str, voice_name: str, speed: float, volume: float) -> tuple[np.ndarray, int]:
    voice = _get_piper_voice(voice_name)
    length_scale = max(0.4, min(2.5, 1.0 / max(0.25, speed)))
    syn_cfg = SynthesisConfig(
        length_scale=length_scale,
        volume=max(0.1, min(2.0, volume)),
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=syn_cfg)
    return audio_fx.read_wav_pcm(buf.getvalue())


def _get_sapi5_voices() -> list[dict]:
    if pyttsx3 is None:
        return []
    with _sapi_lock:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
        try:
            eng = pyttsx3.init()
            voices = eng.getProperty("voices") or []
        except Exception:
            return []
        finally:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass
        return [{
            "id": v.id,
            "name": v.id,
            "display": f"{v.name} — Windows Built-in",
            "language": "en-US",
            "engine": "sapi5",
        } for v in voices]


def _synth_sapi5(text: str, voice_id: str, speed: float, volume: float) -> tuple[np.ndarray, int]:
    if pyttsx3 is None:
        raise RuntimeError("SAPI5 requires Windows with the pyttsx3 package installed.")
    with _sapi_lock:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            eng = pyttsx3.init()
            if voice_id:
                eng.setProperty("voice", voice_id)
            eng.setProperty("rate", int(round(180 * max(0.5, min(2.0, speed)))))
            eng.setProperty("volume", max(0.0, min(1.0, volume)))
            eng.save_to_file(text, tmp_path)
            eng.runAndWait()
            eng.stop()
            return audio_fx.read_wav_pcm(Path(tmp_path).read_bytes())
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass


def _synth_text_with_pauses(
    text: str, engine: str, voice: str, speed: float, volume: float
) -> tuple[np.ndarray, int, list[tuple[float, float, str]]]:
    processed_text = _apply_dictionary(text)
    tokens = PAUSE_PATTERN.split(processed_text)
    target_rate = 22050
    chunks: list[np.ndarray] = []
    segments: list[tuple[float, float, str]] = []
    cursor = 0.0

    for i, token in enumerate(tokens):
        if i % 2 == 1:
            pause_sec = min(10.0, max(0.1, float(token)))
            silence = np.zeros(int(round(pause_sec * target_rate)), dtype=np.int16)
            chunks.append(silence)
            cursor += pause_sec
        else:
            part = token.strip()
            if not part:
                continue
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", part) if s.strip()]
            if not sentences:
                sentences = [part]
            for sent in sentences:
                if engine == "piper":
                    samples, rate = _synth_piper(sent, voice, speed, volume)
                else:
                    samples, rate = _synth_sapi5(sent, voice, speed, volume)
                samples = audio_fx.resample_int16(samples, rate, target_rate)
                dur = len(samples) / target_rate
                chunks.append(samples)
                segments.append((cursor, cursor + dur, sent))
                cursor += dur

    if not chunks:
        return np.zeros(target_rate // 10, dtype=np.int16), target_rate, []

    return np.concatenate(chunks), target_rate, segments


def _apply_post_fx(
    samples: np.ndarray,
    rate: int,
    pitch: float,
    fx: str,
    normalize: bool,
    bgm_name: Optional[str],
    bgm_volume: float,
    bgm_ducking: bool,
) -> np.ndarray:
    if abs(pitch) >= 0.1:
        samples = audio_fx.pitch_shift(samples, pitch)
    if fx and fx != "none":
        samples = audio_fx.apply_voice_fx(samples, rate, fx)
    if normalize:
        samples = audio_fx.normalize_and_fade(samples, rate, normalize=True)
    if bgm_name:
        safe_bgm = re.sub(r"[^a-zA-Z0-9_.-]", "", bgm_name)
        bgm_path = BGM_DIR / safe_bgm
        if bgm_path.exists():
            samples = audio_fx.mix_background_music(
                samples, rate, bgm_path.read_bytes(), bgm_volume=bgm_volume, ducking=bgm_ducking
            )
    return samples


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(
        content=(BASE_DIR / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/status")
async def status():
    piper_models = _get_piper_models()
    sapi_voices = await asyncio.to_thread(_get_sapi5_voices)
    return {
        "offline": True,
        "piper_count": len(piper_models),
        "sapi5_count": len(sapi_voices),
    }


@app.get("/voices")
async def list_voices():
    piper_models = _get_piper_models()
    sapi_voices = await asyncio.to_thread(_get_sapi5_voices)
    return {
        "piper": piper_models,
        "sapi5": sapi_voices,
        "total": len(piper_models) + len(sapi_voices),
    }


@app.post("/generate")
async def generate_speech(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(req.text) > 25000:
        raise HTTPException(status_code=400, detail="Text too long (max 25,000 chars).")

    def _run():
        samples, rate, segments = _synth_text_with_pauses(
            req.text, req.engine, req.voice, req.speed, req.volume
        )
        samples = _apply_post_fx(
            samples, rate, req.pitch, req.fx, req.normalize, req.bgm_name, req.bgm_volume, req.bgm_ducking
        )
        return samples, rate, segments

    try:
        samples, rate, segments = await asyncio.to_thread(_run)
        wav_bytes = audio_fx.write_wav_bytes(samples, rate)
        clip_id = uuid.uuid4().hex[:12]
        (OUTPUT_DIR / f"{clip_id}.wav").write_bytes(wav_bytes)
        duration = len(samples) / rate
        _record_clip(clip_id, req.text.strip(), req.engine, req.voice, duration, segments)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Clip-Id": clip_id,
                "X-Duration": f"{duration:.2f}",
                "Content-Disposition": f"inline; filename={clip_id}.wav",
            },
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS error: {str(e)}")


@app.post("/dialogue")
async def generate_dialogue(req: DialogueRequest):
    valid_lines = [ln for ln in req.lines if ln.text.strip()]
    if not valid_lines:
        raise HTTPException(status_code=400, detail="Add at least one dialogue line with text.")

    def _run():
        target_rate = 22050
        gap_samples = np.zeros(int(round(max(0.0, req.gap_seconds) * target_rate)), dtype=np.int16)
        all_chunks: list[np.ndarray] = []
        all_segments: list[tuple[float, float, str]] = []
        cursor = 0.0

        for idx, line in enumerate(valid_lines):
            samples, rate, segs = _synth_text_with_pauses(
                line.text, line.engine, line.voice, line.speed, line.volume
            )
            samples = audio_fx.resample_int16(samples, rate, target_rate)
            all_chunks.append(samples)
            for s_start, s_end, s_text in segs:
                label = f"{line.speaker}: {s_text}" if line.speaker else s_text
                all_segments.append((cursor + s_start, cursor + s_end, label))
            cursor += len(samples) / target_rate
            if idx < len(valid_lines) - 1 and len(gap_samples) > 0:
                all_chunks.append(gap_samples)
                cursor += req.gap_seconds

        merged = np.concatenate(all_chunks)
        merged = _apply_post_fx(
            merged, target_rate, req.pitch, req.fx, req.normalize, req.bgm_name, req.bgm_volume, req.bgm_ducking
        )
        return merged, target_rate, all_segments

    try:
        samples, rate, segments = await asyncio.to_thread(_run)
        wav_bytes = audio_fx.write_wav_bytes(samples, rate)
        clip_id = uuid.uuid4().hex[:12]
        (OUTPUT_DIR / f"{clip_id}.wav").write_bytes(wav_bytes)
        duration = len(samples) / rate
        title = f"Dialogue ({len(valid_lines)} lines): {valid_lines[0].text}"
        _record_clip(clip_id, title, "multi", "Dialogue", duration, segments)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Clip-Id": clip_id,
                "X-Duration": f"{duration:.2f}",
                "Content-Disposition": f"inline; filename={clip_id}.wav",
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dialogue error: {str(e)}")


@app.post("/batch")
async def generate_batch(req: BatchRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if req.split_mode == "chapters":
        parts = [p.strip() for p in re.split(r"(?=^#{1,3}\s+|^Chapter\s+\d+)", req.text, flags=re.MULTILINE | re.IGNORECASE) if p.strip()]
    else:
        parts = [p.strip() for p in re.split(r"\n\s*\n", req.text) if p.strip()]

    if not parts:
        parts = [req.text.strip()]

    def _run():
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, part in enumerate(parts[:50], start=1):
                samples, rate, segments = _synth_text_with_pauses(
                    part, req.engine, req.voice, req.speed, req.volume
                )
                samples = _apply_post_fx(
                    samples, rate, req.pitch, req.fx, req.normalize, None, 0.0, False
                )
                wav_bytes = audio_fx.write_wav_bytes(samples, rate)
                srt_text = _build_srt(segments)
                zf.writestr(f"{idx:02d}_part.wav", wav_bytes)
                zf.writestr(f"{idx:02d}_part.srt", srt_text)
        zip_buf.seek(0)
        return zip_buf.getvalue()

    try:
        zip_bytes = await asyncio.to_thread(_run)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=audiobook_chapters.zip"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch error: {str(e)}")


# ── Dictionary, BGM, Document & History Routes ────────────────────────────────

@app.get("/dictionary")
async def get_dictionary():
    return {"entries": _load_dictionary()}


@app.post("/dictionary")
async def save_dictionary(payload: DictionaryPayload):
    cleaned = {k.strip(): v.strip() for k, v in payload.entries.items() if k.strip() and v.strip()}
    DICT_FILE.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    return {"entries": cleaned}


@app.post("/preview")
async def preview_voice(req: PreviewRequest):
    """Synthesize a quick 2-second voice preview without saving to history."""
    sample_text = "Hello! This is a quick preview of how my voice sounds."
    try:
        samples, rate, _ = await asyncio.to_thread(
            _synth_text_with_pauses, sample_text, req.engine, req.voice, 1.0, 1.0
        )
        wav_bytes = audio_fx.write_wav_bytes(samples, rate)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preview error: {e}")


@app.post("/bgm/generate")
async def generate_ambient_bgm(req: AmbientRequest):
    """Generate a procedural ambient .wav track locally into ./bgm."""
    filename = f"ambient_{req.preset}.wav"
    wav_bytes = await asyncio.to_thread(audio_fx.generate_ambient_wav, req.preset)
    (BGM_DIR / filename).write_bytes(wav_bytes)
    return {"generated": filename}


@app.get("/bgm")
async def list_bgm():
    files = sorted([p.name for p in BGM_DIR.glob("*.wav")])
    return {"tracks": files}


@app.post("/bgm")
async def upload_bgm(file: UploadFile = File(...)):
    name = Path(file.filename or "track.wav").name
    if not name.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported for offline BGM.")
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
    raw = await file.read()
    # Validate readable WAV
    try:
        audio_fx.read_wav_pcm(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid WAV file: {e}")
    (BGM_DIR / safe_name).write_bytes(raw)
    return {"uploaded": safe_name}


@app.delete("/bgm/{name}")
async def delete_bgm(name: str):
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "", name)
    p = BGM_DIR / safe_name
    if p.exists():
        p.unlink()
    return {"deleted": safe_name}


@app.post("/extract-text")
async def extract_text(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    raw = await file.read()

    if name.endswith((".txt", ".md", ".csv", ".srt")):
        text = raw.decode("utf-8", errors="replace")
    elif name.endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                xml_data = zf.read("word/document.xml")
            root = ET.fromstring(xml_data)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paragraphs = []
            for p in root.findall(".//w:p", ns):
                runs = [t.text for t in p.findall(".//w:t", ns) if t.text]
                if runs:
                    paragraphs.append("".join(runs))
            text = "\n\n".join(paragraphs)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read .docx: {e}")
    else:
        raise HTTPException(status_code=400, detail="Supported formats: .txt, .md, .docx")

    return {"filename": file.filename, "text": text[:25000], "chars": len(text)}


@app.get("/history")
async def get_history():
    return {"items": _load_history()}


@app.get("/clips/{clip_id}/audio")
async def get_clip_audio(clip_id: str, download: bool = False, format: Literal["wav", "mp3", "ogg"] = "wav"):
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
    path = OUTPUT_DIR / f"{safe_id}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip not found.")

    if format == "wav":
        if download:
            return FileResponse(path, media_type="audio/wav", filename=f"voice_{safe_id}.wav")
        return FileResponse(path, media_type="audio/wav")

    samples, rate = audio_fx.read_wav_pcm(path.read_bytes())
    if format == "mp3":
        data = await asyncio.to_thread(audio_fx.encode_mp3_bytes, samples, rate)
        media_type = "audio/mpeg"
    else:
        data = await asyncio.to_thread(audio_fx.encode_ogg_bytes, samples, rate)
        media_type = "audio/ogg"

    disp = f"attachment; filename=voice_{safe_id}.{format}" if download else f"inline; filename=voice_{safe_id}.{format}"
    return Response(content=data, media_type=media_type, headers={"Content-Disposition": disp})


@app.get("/clips/{clip_id}/srt")
async def get_clip_srt(clip_id: str):
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
    path = OUTPUT_DIR / f"{safe_id}.srt"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Subtitles not found.")
    return FileResponse(path, media_type="text/plain", filename=f"voice_{safe_id}.srt")


@app.get("/clips/{clip_id}/captions")
async def get_clip_captions(clip_id: str):
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
    path = OUTPUT_DIR / f"{safe_id}.captions.json"
    if not path.exists():
        return {"captions": []}
    return {"captions": json.loads(path.read_text(encoding="utf-8"))}


@app.delete("/clips/{clip_id}")
async def delete_clip(clip_id: str):
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
    for ext in (".wav", ".srt", ".captions.json"):
        p = OUTPUT_DIR / f"{safe_id}{ext}"
        if p.exists():
            p.unlink()
    with _history_lock:
        items = [x for x in _load_history() if x["id"] != safe_id]
        _save_history(items)
    return {"deleted": safe_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000)
