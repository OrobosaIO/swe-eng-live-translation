"""Transcribe a Swedish audio file and print the text with timestamps.

Usage:
    python scripts/transcribe_file.py path/to/audio.m4a
"""

import argparse
import sys
import time
from pathlib import Path

# Let this script import the app package when run from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.transcribe import Transcriber  # noqa: E402


def fmt(seconds: float) -> str:
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:04.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a Swedish audio file.")
    parser.add_argument("audio", help="path to an audio file (wav, mp3, m4a, ...)")
    args = parser.parse_args()

    settings = load_settings()
    print(
        f"Device: {settings['device']}  compute: {settings['compute_type']}  "
        f"model: kb-whisper-{settings['whisper_size']}"
    )

    t0 = time.perf_counter()
    transcriber = Transcriber(
        settings["whisper_size"],
        settings["device"],
        settings["compute_type"],
        settings["models_dir"],
    )
    print(f"Model loaded in {time.perf_counter() - t0:.1f} s\n")

    t0 = time.perf_counter()
    segments, duration = transcriber.transcribe(args.audio)
    elapsed = time.perf_counter() - t0

    for seg in segments:
        print(f"[{fmt(seg.start)} -> {fmt(seg.end)}] {seg.text}")

    # Real-time factor: below 1.0 means faster than the audio plays.
    rtf = elapsed / duration if duration else 0
    print(f"\nAudio: {duration:.1f} s  processing: {elapsed:.1f} s  real-time factor: {rtf:.2f}")


if __name__ == "__main__":
    main()
