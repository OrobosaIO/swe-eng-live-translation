import pytest

from app.translate import Translator


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="convert_translation_model.py"):
        Translator(tmp_path, device="cpu", compute_type="int8")
