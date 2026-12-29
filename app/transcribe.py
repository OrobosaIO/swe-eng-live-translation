"""Swedish speech to Swedish text with KB-Whisper and faster-whisper."""

from dataclasses import dataclass

import numpy as np
from faster_whisper import WhisperModel


@dataclass
class Segment:
    start: float  # seconds
    end: float  # seconds
    text: str


class Transcriber:
    """Loads a KB-Whisper model once and turns Swedish audio into text."""

    def __init__(self, size: str, device: str, compute_type: str, models_dir):
        self.model_name = f"KBLab/kb-whisper-{size}"
        # The first run downloads the model into models_dir. Later runs reuse it.
        self.model = WhisperModel(
            self.model_name,
            device=device,
            compute_type=compute_type,
            download_root=str(models_dir),
        )

    def transcribe(self, audio: "str | np.ndarray") -> tuple[list[Segment], float]:
        """Transcribe a file path, or a float32 NumPy array of 16 kHz mono audio.

        Returns the segments and the audio length in seconds.
        """
        segments, info = self.model.transcribe(
            audio,
            language="sv",
            vad_filter=True,  # skip silence, using the Silero model bundled with faster-whisper
            condition_on_previous_text=False,  # stops one mistake repeating through the text
        )
        # faster-whisper returns a lazy generator; the work happens as we loop over it.
        result = [Segment(s.start, s.end, s.text.strip()) for s in segments]
        return result, info.duration
