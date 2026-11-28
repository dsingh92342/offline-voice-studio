"""
Download the Piper neural voice models used by Voice Studio.

Models are not committed to the repository (~60 MB each), so run this once
after installing dependencies:

    python scripts/download_models.py              # all voices
    python scripts/download_models.py --voice en_US-lessac-medium
    python scripts/download_models.py --list

Files land in ./models/ and are picked up automatically by the app.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# voice id -> path on HuggingFace (without the .onnx / .onnx.json suffix)
VOICES: dict[str, str] = {
    "en_US-lessac-medium": "en/en_US/lessac/medium/en_US-lessac-medium",
    "en_US-ryan-medium": "en/en_US/ryan/medium/en_US-ryan-medium",
    "en_GB-alan-medium": "en/en_GB/alan/medium/en_GB-alan-medium",
    "hi_IN-pratham-medium": "hi/hi_IN/pratham/medium/hi_IN-pratham-medium",
}

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total:
                pct = done / total * 100
                sys.stdout.write(f"\r  {pct:5.1f}%  {done / 1e6:6.1f} / {total / 1e6:.1f} MB")
                sys.stdout.flush()
    if total:
        sys.stdout.write("\n")
    tmp.replace(dest)


def fetch(voice: str) -> None:
    if voice not in VOICES:
        raise SystemExit(f"Unknown voice '{voice}'. Use --list to see options.")
    MODELS_DIR.mkdir(exist_ok=True)
    for suffix in (".onnx", ".onnx.json"):
        dest = MODELS_DIR / f"{voice}{suffix}"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"✓ {dest.name} already present, skipping")
            continue
        print(f"↓ {dest.name}")
        _download(f"{BASE_URL}/{VOICES[voice]}{suffix}", dest)
    print(f"✓ {voice} ready\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voice", action="append", metavar="ID", help="voice to download (repeatable, default: all)")
    parser.add_argument("--list", action="store_true", help="list available voices and exit")
    args = parser.parse_args()

    if args.list:
        print("\n".join(VOICES))
        return

    for voice in args.voice or list(VOICES):
        fetch(voice)
    print("Done. Start the app with: python -m uvicorn main:app --port 8000")


if __name__ == "__main__":
    main()
