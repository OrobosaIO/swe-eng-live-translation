"""Convert the Swedish-to-English model into CTranslate2 format. Run this once.

The official Helsinki-NLP model is published in PyTorch format. The app runs
models with CTranslate2 instead (no PyTorch), so we convert it once here.

Needs the extra tools in requirements-convert.txt.

Usage:
    python scripts/convert_translation_model.py
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402

SOURCE_MODEL = "Helsinki-NLP/opus-mt-sv-en"
# The main branch only has pytorch_model.bin, an old "pickle" file that can run code
# when loaded. This commit (pull request 4 on the official repo, made by Hugging Face's
# SFconvertbot) adds model.safetensors, which only holds numbers. Pinned for safety.
SOURCE_REVISION = "a66266b25c226b4666d58f8b8c1ee62a74386cfc"


def main() -> None:
    settings = load_settings()
    output_dir: Path = settings["translation_model_dir"]

    if (output_dir / "model.bin").exists():
        print(f"Already converted: {output_dir}")
        return

    try:
        from ctranslate2.converters import TransformersConverter
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("Missing tools. Run: pip install -r requirements-convert.txt")

    # 1. Download the official model files into models/.
    print(f"Downloading {SOURCE_MODEL} ...")
    source_dir = Path(
        snapshot_download(
            SOURCE_MODEL,
            revision=SOURCE_REVISION,
            cache_dir=str(settings["models_dir"]),
            allow_patterns=["*.json", "*.spm", "model.safetensors"],
        )
    )

    # 2. Convert the weights. This step uses PyTorch and transformers.
    print(f"Converting to {output_dir} ...")
    TransformersConverter(str(source_dir)).convert(str(output_dir), force=True)

    # 3. Copy the tokenizer files the app needs to split and join text.
    for name in ("source.spm", "target.spm"):
        shutil.copy(source_dir / name, output_dir / name)

    print("Done.")


if __name__ == "__main__":
    main()
