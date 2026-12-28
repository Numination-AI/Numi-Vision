from __future__ import annotations

import asyncio
import hmac
import logging
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse

from .model import ModelRuntimeError, NumiImageGenerator
from .prompts import build_generation_prompt
from .schemas import GeneratedImage, GenerationRequest, GenerationResponse
from .settings import Settings
from .storage import ImageStorage

logger = logging.getLogger("numi_vision")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def create_app(
    settings: Settings | None = None,
    generator: Any | None = None,
    storage: ImageStorage | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    generator = generator or NumiImageGenerator(settings)
    storage = storage or ImageStorage(settings.output_dir)
    inference_lock = asyncio.Lock()

    async def authenticate(authorization: str | None = Header(default=None)) -> None:
        if not settings.api_key:
            if settings.host in _LOOPBACK_HOSTS:
                return
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "api_key_not_configured",
                    "message": "Set NUMI_VISION_API_KEY before exposing this server to a network.",
                },
            )

        expected = f"Bearer {settings.api_key}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "invalid_api_key", "message": "A valid bearer token is required."},
                headers={"WWW-Authenticate": "Bearer"},
            )

    app = FastAPI(
        title="Numi-Vision",
        version="0.2.0",
        description="Private PyTorch text-to-image generation service for Numination.",
    )
    app.state.generator = generator
    app.state.storage = storage

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "model_loaded": bool(generator.loaded),
            "model": settings.model_id,
            "task": "photorealistic-text-to-image",
        }

    @app.get("/v1/models", dependencies=[Depends(authenticate)])
    async def models() -> dict[str, Any]:
        return {
            "data": [
                {
                    "id": "numi-vision",
                    "foundation_model": settings.model_id,
                    "loaded": bool(generator.loaded),
                    "task": "text-to-image",
                }
            ]
        }

    @app.post(
        "/v1/images/generations",
        response_model=GenerationResponse,
        dependencies=[Depends(authenticate)],
    )
    async def generate_images(body: GenerationRequest, request: Request) -> GenerationResponse:
        if inference_lock.locked():
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "gpu_worker_busy",
                    "message": "This GPU worker is processing another image. Retry shortly.",
                },
                headers={"Retry-After": "5"},
            )

        async with inference_lock:
            prompt = build_generation_prompt(body.prompt)
            try:
                image = await asyncio.to_thread(
                    generator.generate,
                    prompt=prompt,
                    width=body.width,
                    height=body.height,
                    steps=body.num_inference_steps,
                    guidance_scale=body.guidance_scale,
                    seed=body.seed,
                )
            except ModelRuntimeError as exc:
                logger.warning("Numi-Vision inference unavailable: %s", exc)
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={"code": "model_unavailable", "message": str(exc)},
                ) from exc
            except Exception as exc:
                logger.exception("Unexpected image generation failure")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={"code": "generation_failed", "message": "Image generation failed."},
                ) from exc

            image_id, _ = storage.save(image)
            base_url = settings.public_base_url or str(request.base_url).rstrip("/")
            image_url = f"{base_url}/v1/images/{image_id}"
            generated = GeneratedImage(
                id=image_id,
                url=image_url,
                width=image.width,
                height=image.height,
                seed=body.seed,
            )

        return GenerationResponse(created=int(time.time()), model="numi-vision", data=[generated])

    @app.get("/v1/images/{image_id}", dependencies=[Depends(authenticate)])
    async def get_image(image_id: str) -> FileResponse:
        image_path: Path | None = storage.get(image_id)
        if image_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
        return FileResponse(
            image_path,
            media_type="image/png",
            filename=f"numi-vision-{image_id}.png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    return app


app = create_app()
