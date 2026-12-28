from __future__ import annotations

import threading
from typing import Any

from PIL import Image

from .config import Settings


class ModelUnavailable(RuntimeError):
    """Raised when the generation model cannot be loaded or executed."""


class Flux2KleinGenerator:
    """Lazy-loaded FLUX.2 [klein] 4B Base inference wrapper.

    PyTorch and Diffusers are imported only when the first generation request
    arrives. This lets API health checks and unit tests run without a GPU.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline: Any | None = None
        self._load_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def _get_pipeline(self) -> tuple[Any, Any]:
        if self._pipeline is not None:
            import torch

            return self._pipeline, torch

        with self._load_lock:
            if self._pipeline is not None:
                import torch

                return self._pipeline, torch

            try:
                import torch
                from diffusers import Flux2KleinPipeline
            except ImportError as exc:
                raise ModelUnavailable(
                    "Generation dependencies are missing. Install the GPU extra: pip install -e '.[gpu]'."
                ) from exc

            if not torch.cuda.is_available():
                raise ModelUnavailable(
                    "FLUX.2 klein 4B requires a CUDA-capable NVIDIA GPU for this server configuration."
                )

            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
            if self.settings.cache_dir is not None:
                load_kwargs["cache_dir"] = str(self.settings.cache_dir)

            try:
                pipeline = Flux2KleinPipeline.from_pretrained(
                    self.settings.model_id,
                    **load_kwargs,
                )
                if self.settings.cpu_offload:
                    pipeline.enable_model_cpu_offload()
                else:
                    pipeline.to("cuda")
                pipeline.set_progress_bar_config(disable=True)
            except Exception as exc:
                raise ModelUnavailable(
                    "The generation checkpoint could not be loaded. Check model access, disk space, CUDA and dependencies."
                ) from exc

            self._pipeline = pipeline
            return pipeline, torch

    def generate(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
    ) -> Image.Image:
        pipeline, torch = self._get_pipeline()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        try:
            result = pipeline(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            if not result.images:
                raise ModelUnavailable("The model returned no image.")
            return result.images[0].convert("RGB")
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise ModelUnavailable(
                "GPU memory is insufficient for this image size. Reduce resolution or use a GPU with more VRAM."
            ) from exc
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelUnavailable("Image generation failed inside the model runtime.") from exc
