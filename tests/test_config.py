from app import config


def _clear_env(monkeypatch):
    for name in ("DEVICE", "COMPUTE_TYPE", "WHISPER_SIZE", "MODELS_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_with_gpu(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(config, "_gpu_available", lambda: True)
    s = config.load_settings()
    assert (s["device"], s["compute_type"], s["whisper_size"]) == ("cuda", "float16", "medium")


def test_defaults_without_gpu(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(config, "_gpu_available", lambda: False)
    s = config.load_settings()
    assert (s["device"], s["compute_type"], s["whisper_size"]) == ("cpu", "int8", "small")


def test_models_dir_is_inside_project(monkeypatch):
    _clear_env(monkeypatch)
    assert config.load_settings()["models_dir"] == config.PROJECT_DIR / "models"


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_gpu_available", lambda: True)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("COMPUTE_TYPE", "int8_float32")
    monkeypatch.setenv("WHISPER_SIZE", "base")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    s = config.load_settings()
    assert s["device"] == "cpu"
    assert s["compute_type"] == "int8_float32"
    assert s["whisper_size"] == "base"
    assert s["models_dir"] == tmp_path


def test_translation_model_dir_default_and_override(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    monkeypatch.delenv("TRANSLATION_MODEL_DIR", raising=False)
    assert config.load_settings()["translation_model_dir"] == (
        config.PROJECT_DIR / "models" / "opus-mt-sv-en-ct2"
    )
    monkeypatch.setenv("TRANSLATION_MODEL_DIR", str(tmp_path))
    assert config.load_settings()["translation_model_dir"] == tmp_path
