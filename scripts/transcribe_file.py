"""Transcribe a Swedish audio file and translate it to English.

Usage:
    python scripts/transcribe_file.py path/to/audio.m4a
    python scripts/transcribe_file.py path/to/audio.m4a --no-translate
"""

import argparse
import sys
import time
from pathlib import Path

# Let this script import the app package when run from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.transcribe import Transcriber  # noqa: E402
from app.translate import Translator  # noqa: E402


def fmt(seconds: float) -> str:
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:04.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe and translate a Swedish audio file.")
    parser.add_argument("audio", help="path to an audio file (wav, mp3, m4a, ...)")
    parser.add_argument("--no-translate", action="store_true", help="only show the Swedish text")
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
    translator = None
    if not args.no_translate:
        try:
            translator = Translator(
                settings["translation_model_dir"], settings["device"], settings["compute_type"]
            )
        except FileNotFoundError as error:
            sys.exit(str(error))
    print(f"Models loaded in {time.perf_counter() - t0:.1f} s\n")

    # Step 1: Swedish speech to Swedish text.
    t0 = time.perf_counter()
    segments, duration = transcriber.transcribe(args.audio)
    transcribe_time = time.perf_counter() - t0

    # Step 2: Swedish text to English text, all segments in one batch.
    t0 = time.perf_counter()
    english = translator.translate([s.text for s in segments]) if translator else []
    translate_time = time.perf_counter() - t0

    indent = " " * 21  # lines the EN text up under the SV text
    for i, seg in enumerate(segments):
        print(f"[{fmt(seg.start)} -> {fmt(seg.end)}] SV: {seg.text}")
        if translator:
            print(f"{indent}EN: {english[i]}")

    # Real-time factor: below 1.0 means faster than the audio plays.
    total = transcribe_time + translate_time
    rtf = total / duration if duration else 0
    print(
        f"\nAudio: {duration:.1f} s  transcription: {transcribe_time:.1f} s  "
        f"translation: {translate_time:.2f} s  real-time factor: {rtf:.2f}"
    )


if __name__ == "__main__":
    main()
