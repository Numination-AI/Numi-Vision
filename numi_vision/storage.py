from __future__ import annotations

import re
import uuid
from pathlib import Path

from PIL import Image


_IMAGE_ID = re.compile(r"^[0-9a-f]{32}$")


class ImageStorage:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, image: Image.Image) -> tuple[str, Path]:
        image_id = uuid.uuid4().hex
        destination = self.output_dir / f"{image_id}.png"
        temporary = self.output_dir / f".{image_id}.tmp.png"
        image.convert("RGB").save(temporary, format="PNG", optimize=True)
        temporary.replace(destination)
        return image_id, destination

    def get(self, image_id: str) -> Path | None:
        if not _IMAGE_ID.fullmatch(image_id):
            return None
        path = self.output_dir / f"{image_id}.png"
        return path if path.is_file() else None
