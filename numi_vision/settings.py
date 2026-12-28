from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"


@dataclass(frozen=True, slots=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 9780
    model_id: str = DEFAULT_MODEL_ID
    output_dir: Path = Path("./data/generated")
    cache_dir: Path | None = None
    api_key: str | None = None
    public_base_url: str | None = None
    cpu_offload: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        cache = os.getenv("NUMI_VISION_CACHE_DIR")
        api_key = os.getenv("NUMI_VISION_API_KEY")
        public_url = os.getenv("NUMI_VISION_PUBLIC_BASE_URL")
        return cls(
            host=os.getenv("NUMI_VISION_HOST", "127.0.0.1"),
            port=int(os.getenv("NUMI_VISION_PORT", "9780")),
            model_id=os.getenv("NUMI_VISION_MODEL_ID", DEFAULT_MODEL_ID),
            output_dir=Path(os.getenv("NUMI_VISION_OUTPUT_DIR", "./data/generated")),
            cache_dir=Path(cache) if cache else None,
            api_key=api_key or None,
            public_base_url=public_url.rstrip("/") if public_url else None,
            cpu_offload=os.getenv("NUMI_VISION_CPU_OFFLOAD", "true").lower()
            in {"1", "true", "yes", "on"},
        )
