from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


_TRUE_VALUES = {"1", "true", "yes", "on"}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in _TRUE_VALUES


@dataclass(frozen=True, slots=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 9780
    model_id: str = "black-forest-labs/FLUX.2-klein-base-4B"
    output_dir: Path = Path("./data/generated")
    cache_dir: Path | None = None
    api_key: str | None = None
    public_base_url: str | None = None
    cpu_offload: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        cache_value = os.getenv("NUMI_VISION_CACHE_DIR")
        api_key = os.getenv("NUMI_VISION_API_KEY")
        public_base_url = os.getenv("NUMI_VISION_PUBLIC_BASE_URL")
        return cls(
            host=os.getenv("NUMI_VISION_HOST", "127.0.0.1"),
            port=int(os.getenv("NUMI_VISION_PORT", "9780")),
            model_id=os.getenv(
                "NUMI_VISION_GENERATION_MODEL",
                "black-forest-labs/FLUX.2-klein-base-4B",
            ),
            output_dir=Path(os.getenv("NUMI_VISION_OUTPUT_DIR", "./data/generated")),
            cache_dir=Path(cache_value) if cache_value else None,
            api_key=api_key or None,
            public_base_url=public_base_url.rstrip("/") if public_base_url else None,
            cpu_offload=_env_bool("NUMI_VISION_CPU_OFFLOAD", True),
        )
