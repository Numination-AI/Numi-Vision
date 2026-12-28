from __future__ import annotations

import threading
from typing import Any

from PIL import Image

from .settings import Settings


class ModelRuntimeError(RuntimeError):
    """Raised when model dependencies, weights or GPU execution are unavailable."""


class NumiImageGenerator:
    """Local FLUX.2 Klein image inference powered by PyTorch and Diffusers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline: Any | None = None
        self._torch: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        if self.loaded:
            return

        with self._load_lock:
            if self.loaded:
                return

            try:
                import torch
                from diffusers import Flux2KleinPipeline
            except ImportError as exc:
                raise ModelRuntimeError(
                    "PyTorch/Diffusers dependencies are missing. Install the GPU extra with "
                    "pip install -e '.[gpu]' after installing the matching CUDA build of PyTorch."
                ) from exc

            if not torch.cuda.is_available():
                raise ModelRuntimeError(
                    "No CUDA GPU was detected. Run Numi-Vision on a GPU server with a supported "
                    "NVIDIA GPU; the selected 4B checkpoint needs approximately 13 GB of VRAM."
                )

            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_options: dict[str, Any] = {"torch_dtype": dtype}
            if self.settings.cache_dir is not None:
                load_options["cache_dir"] = str(self.settings.cache_dir)

            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                pipeline = Flux2KleinPipeline.from_pretrained(
                    self.settings.model_id,
                    **load_options,
                )
                if self.settings.cpu_offload:
                    pipeline.enable_model_cpu_offload()
                else:
                    pipeline.to("cuda")
                pipeline.set_progress_bar_config(disable=True)
            except Exception as exc:
                raise ModelRuntimeError(
                    "Could not load the image checkpoint. Check Hugging Face access, available disk "
                    "space, CUDA compatibility and the selected model ID."
                ) from exc

            self._torch = torch
            self._pipeline = pipeline

    def generate(
        self,
        *,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 50,
        guidance_scale: float = 4.0,
        seed: int = 0,
    ) -> Image.Image:
        if self._inference_lock.locked():
            raise ModelRuntimeError("This model worker is already generating an image.")

        with self._inference_lock:
            self.load()
            assert self._pipeline is not None
            assert self._torch is not None
            torch = self._torch
            random_generator = torch.Generator(device="cuda").manual_seed(int(seed))
            try:
                with torch.inference_mode():
                    result = self._pipeline(
                        prompt=prompt,
                        width=width,
                        height=height,
                        guidance_scale=guidance_scale,
                        num_inference_steps=steps,
                        generator=random_generator,
                    )
                if not result.images:
                    raise ModelRuntimeError("The image model returned an empty result.")
                return result.images[0].convert("RGB")
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise ModelRuntimeError(
                    "The GPU ran out of memory. Keep CPU offload enabled or reduce image resolution."
                ) from exc
            except ModelRuntimeError:
                raise
            except Exception as exc:
                raise ModelRuntimeError("The image generation pass failed.") from exc
