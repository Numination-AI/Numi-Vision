from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from numi_vision.api import create_app
from numi_vision.settings import Settings


class FakeGenerator:
    loaded = False

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(self, **kwargs: object) -> Image.Image:
        self.loaded = True
        self.calls.append(kwargs)
        return Image.new("RGB", (int(kwargs["width"]), int(kwargs["height"])), (90, 120, 160))


def build_client(tmp_path: Path) -> tuple[TestClient, FakeGenerator]:
    settings = Settings(
        host="127.0.0.1",
        output_dir=tmp_path / "generated",
        api_key="test-secret",
        model_id="test-foundation",
    )
    generator = FakeGenerator()
    app = create_app(settings=settings, generator=generator)
    return TestClient(app), generator


def test_health_does_not_load_model(tmp_path: Path) -> None:
    client, generator = build_client(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False
    assert generator.calls == []


def test_generation_returns_stored_png(tmp_path: Path) -> None:
    client, generator = build_client(tmp_path)
    response = client.post(
        "/v1/images/generations",
        headers={"Authorization": "Bearer test-secret"},
        json={"prompt": "A real photograph of a mountain lake", "seed": 73},
    )

    assert response.status_code == 200
    payload = response.json()
    item = payload["data"][0]
    assert payload["model"] == "numi-vision"
    assert item["seed"] == 73
    assert item["width"] == 1024
    assert len(generator.calls) == 1
    assert "Photorealistic photograph" in generator.calls[0]["prompt"]

    image_response = client.get(
        f"/v1/images/{item['id']}",
        headers={"Authorization": "Bearer test-secret"},
    )
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/png"
    assert image_response.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_generation_rejects_missing_secret(tmp_path: Path) -> None:
    client, _ = build_client(tmp_path)
    response = client.post("/v1/images/generations", json={"prompt": "A photograph of clouds"})
    assert response.status_code == 401


def test_bad_dimensions_are_rejected(tmp_path: Path) -> None:
    client, _ = build_client(tmp_path)
    response = client.post(
        "/v1/images/generations",
        headers={"Authorization": "Bearer test-secret"},
        json={"prompt": "A photograph of a forest", "width": 513},
    )
    assert response.status_code == 422
