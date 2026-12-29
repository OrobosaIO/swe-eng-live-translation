"""Swedish text to English text with opus-mt-sv-en on CTranslate2."""

from pathlib import Path

import ctranslate2
import sentencepiece as spm


class Translator:
    """Loads the translation model once and translates Swedish sentences to English."""

    def __init__(self, model_dir: Path, device: str, compute_type: str):
        model_dir = Path(model_dir)
        if not (model_dir / "model.bin").exists():
            raise FileNotFoundError(
                f"Translation model not found in {model_dir}. "
                "Run: python scripts/convert_translation_model.py"
            )
        self.model = ctranslate2.Translator(
            str(model_dir), device=device, compute_type=compute_type
        )
        # SentencePiece splits text into tokens (word pieces) and joins them back.
        self.sv_tokenizer = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
        self.en_tokenizer = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))

    def translate(self, texts: list[str]) -> list[str]:
        """Translate a batch of Swedish texts. Returns English texts in the same order."""
        if not texts:
            return []
        # The model expects each input to end with the end-of-sentence token "</s>".
        tokens = [self.sv_tokenizer.encode(t, out_type=str) + ["</s>"] for t in texts]
        results = self.model.translate_batch(tokens)
        return [self.en_tokenizer.decode(r.hypotheses[0]) for r in results]
