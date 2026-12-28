from __future__ import annotations

import asyncio
import base64
import hmac
import logging
import secrets
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse

from .config import Settings
from .pipeline import Flux2KleinGenerator, ModelUnavailable
from .schemas import GeneratedImage, GenerationRequest, GenerationResponse
from .storage import ImageStorage

logger = logging.getLogger("numi_vision.api")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def create_app(
    settings: Settings | None = None,
    generator: Any | None = None,
    storage: ImageStorage | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    generator = generator or Flux2KleinGenerator(settings)
    storage = storage or ImageStorage(settings.output_dir)
    generation_lock = asyncio.Lock()

    async def authenticate(authorization: str | None = Header(default=None)) -> None:
        if settings.api_key:
            expected = f"Bearer {settings.api_key}"
            if authorization is None or not hmac.compare_digest(authorization, expected):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail={"code": "invalid_api_key", "message": "A valid bearer token is required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return

        if settings.host not in _LOCAL_HOSTS:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "api_key_not_configured",
                    "message": "Set NUMI_VISION_API_KEY before exposing the generation server to a network.",
                },
            )

    app = FastAPI(
        title="Numi-Vision Generation API",
        version="0.1.0",
        description="Private text-to-image inference service for the Numination backend.",
    )
    app.state.generator = generator
    app.state.storage = storage

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "model_loaded": bool(generator.loaded),
            "model": settings.model_id,
            "task": "text-to-image",
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "data": [
                {
                    "id": settings.model_id,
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
    async def generate_images(
        body: GenerationRequest,
        request: Request,
    ) -> GenerationResponse:
        if generation_lock.locked():
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"code": "generation_busy", "message": "This GPU worker is processing another generation."},
                headers={"Retry-After": "5"},
            )

        async with generation_lock:
            generated: list[GeneratedImage] = []
            for index in range(body.n):
                seed = body.seed + index if body.seed is not None else secrets.randbits(32)
                try:
                    image = await asyncio.to_thread(
                        generator.generate,
                        prompt=body.prompt,
                        width=body.width,
                        height=body.height,
                        num_inference_steps=body.num_inference_steps,
                        guidance_scale=body.guidance_scale,
                        seed=seed,
                    )
                except ModelUnavailable as exc:
                    logger.warning("Generation model unavailable: %s", exc)
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={"code": "model_unavailable", "message": str(exc)},
                    ) from exc
                except Exception as exc:
                    logger.exception("Unexpected generation failure")
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail={"code": "generation_failed", "message": "Unexpected image generation failure."},
                    ) from exc

                image_id, image_path = storage.save(image)
                image_url: str | None = None
                image_base64: str | None = None
                if body.response_format == "url":
                    base_url = settings.public_base_url or str(request.base_url).rstrip("/")
                    image_url = f"{base_url}/v1/images/{image_id}"
                else:
                    image_base64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

                generated.append(
                    GeneratedImage(
                        id=image_id,
                        url=image_url,
                        b64_json=image_base64,
                        width=image.width,
                        height=image.height,
                        seed=seed,
                    )
                )

        return GenerationResponse(
            created=int(time.time()),
            model=settings.model_id,
            data=generated,
        )

    @app.get(
        "/v1/images/{image_id}",
        name="get_image",
        dependencies=[Depends(authenticate)],
    )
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
