from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def validate_dataset(data_dir: Path) -> tuple[int, list[str]]:
    root = data_dir.resolve()
    manifest = root / "metadata.jsonl"
    if not manifest.is_file():
        return 0, [f"Missing dataset manifest: {manifest}"]

    errors: list[str] = []
    seen: set[str] = set()
    valid = 0
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_number}: invalid JSON ({exc.msg})")
                continue

            filename = item.get("file_name") if isinstance(item, dict) else None
            caption = item.get("text") if isinstance(item, dict) else None
            if not isinstance(filename, str) or not filename.strip():
                errors.append(f"Line {line_number}: file_name must be a non-empty string")
                continue
            if not isinstance(caption, str) or not caption.strip():
                errors.append(f"Line {line_number}: text must be a non-empty caption")
                continue

            image_path = (root / filename).resolve()
            if not image_path.is_relative_to(root):
                errors.append(f"Line {line_number}: image path escapes the dataset directory")
                continue
            if filename in seen:
                errors.append(f"Line {line_number}: duplicate file_name {filename!r}")
                continue
            seen.add(filename)
            if not image_path.is_file():
                errors.append(f"Line {line_number}: image does not exist: {filename}")
                continue

            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    if image.width < 256 or image.height < 256:
                        errors.append(
                            f"Line {line_number}: image must be at least 256x256 pixels ({image.width}x{image.height})"
                        )
                        continue
            except (OSError, UnidentifiedImageError):
                errors.append(f"Line {line_number}: unreadable image: {filename}")
                continue
            valid += 1

    return valid, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a Numi-Vision image/caption dataset.")
    parser.add_argument("data_dir", type=Path, help="Directory containing metadata.jsonl and image files")
    args = parser.parse_args()
    valid, errors = validate_dataset(args.data_dir)

    print(f"Valid samples: {valid}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"Dataset check failed with {len(errors)} error(s).", file=sys.stderr)
        return 1
    if valid == 0:
        print("Dataset is empty; add licensed image/caption pairs before training.", file=sys.stderr)
        return 1
    print("Dataset check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
