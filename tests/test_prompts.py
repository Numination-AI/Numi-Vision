import pytest

from numi_vision.prompts import build_generation_prompt


def test_prompt_is_steered_toward_photography() -> None:
    result = build_generation_prompt("A red bicycle on a rainy street")
    assert result.startswith("A red bicycle on a rainy street")
    assert "Photorealistic photograph" in result
    assert "realistic optical depth of field" in result


def test_blank_prompt_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_generation_prompt("   ")
