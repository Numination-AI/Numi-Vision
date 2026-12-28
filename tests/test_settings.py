from pathlib import Path

from numi_vision.settings import DEFAULT_MODEL_ID, Settings


def test_default_checkpoint_is_flux_klein_base() -> None:
    assert DEFAULT_MODEL_ID == "black-forest-labs/FLUX.2-klein-base-4B"
    assert Settings().model_id == DEFAULT_MODEL_ID


def test_settings_read_output_and_cache_paths(monkeypatch) -> None:
    monkeypatch.setenv("NUMI_VISION_OUTPUT_DIR", "/tmp/numi-output")
    monkeypatch.setenv("NUMI_VISION_CACHE_DIR", "/tmp/numi-cache")
    monkeypatch.setenv("NUMI_VISION_API_KEY", "local-test-key")

    settings = Settings.from_env()

    assert settings.output_dir == Path("/tmp/numi-output")
    assert settings.cache_dir == Path("/tmp/numi-cache")
    assert settings.api_key == "local-test-key"
