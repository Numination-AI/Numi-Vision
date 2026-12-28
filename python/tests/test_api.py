from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from numi_vision.api import create_app
from numi_vision.config import Settings


class FakeGenerator:
    def __init__(self) -> None:
        self.loaded = False
        self.calls: list[dict[str, object]] = []

    def generate(self, **kwargs: object) -> Image.Image:
        self.loaded = True
        self.calls.append(kwargs)
        return Image.new("RGB", (int(kwargs["width"]), int(kwargs["height"])), (20, 40, 80))


def make_client(tmp_path: Path, api_key: str | None = "test-secret") -> tuple[TestClient, FakeGenerator]:
    settings = Settings(
        host="127.0.0.1",
        port=9780,
        model_id="test-model",
        output_dir=tmp_path / "generated",
        api_key=api_key,
    )
    generator = FakeGenerator()
    return TestClient(create_app(settings=settings, generator=generator)), generator


def test_health_does_not_load_weights(tmp_path: Path) -> None:
    client, generator = make_client(tmp_path)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is False
    assert generator.calls == []


def test_generation_saves_image_and_returns_fetchable_url(tmp_path: Path) -> None:
    client, generator = make_client(tmp_path)
    response = client.post(
        "/v1/images/generations",
        headers={"Authorization": "Bearer test-secret"},
        json={"prompt": "A quiet coastal landscape at sunrise", "seed": 123},
    )

    assert response.status_code == 200
    payload = response.json()
    image_data = payload["data"][0]
    assert payload["model"] == "test-model"
    assert image_data["seed"] == 123
    assert image_data["url"].endswith(f"/v1/images/{image_data['id']}")
    assert len(generator.calls) == 1

    image_response = client.get(
        f"/v1/images/{image_data['id']}",
        headers={"Authorization": "Bearer test-secret"},
    )
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/png"
    assert image_response.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_generation_requires_bearer_token(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "A mountain lake"},
    )
    assert response.status_code == 401


def test_invalid_resolution_is_rejected(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    response = client.post(
        "/v1/images/generations",
        headers={"Authorization": "Bearer test-secret"},
        json={"prompt": "A mountain lake", "width": 513},
    )
    assert response.status_code == 422
