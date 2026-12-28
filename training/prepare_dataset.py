#!/usr/bin/env python3
"""Validate a licensed photo dataset and publish it as a private HF imagefolder dataset."""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
RIGHTS_BASES = {"owned", "licensed", "public-domain", "permission"}
PROVENANCE_FIELDS = {"path", "source_url", "creator", "license", "rights_basis"}

@dataclass(frozen=True)
class ImageRecord:
    file_name: str
    sha256: str
    width: int
    height: int
    caption: str
    source_url: str
    creator: str
    license: str
    rights_basis: str

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_provenance(csv_path: Path) -> dict[str, dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = PROVENANCE_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"provenance.csv is missing columns: {', '.join(sorted(missing))}")
        rows = {}
        for row in reader:
            key = (row.get("path") or "").strip().replace("\\", "/")
            if not key or key in rows:
                raise ValueError(f"Empty or duplicate provenance path: {key!r}")
            record = {field: (row.get(field) or "").strip() for field in PROVENANCE_FIELDS}
            if any(not record[field] for field in PROVENANCE_FIELDS):
                raise ValueError(f"Incomplete provenance for {key}")
            if record["rights_basis"] not in RIGHTS_BASES:
                raise ValueError(f"Invalid rights_basis for {key}: {record['rights_basis']}")
            rows[key] = record
    return rows

def scan_dataset(source_dir: Path, provenance_csv: Path, trigger_word: str, min_edge: int = 512) -> list[ImageRecord]:
    if not source_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {source_dir}")
    provenance = load_provenance(provenance_csv)
    images = sorted(p for p in source_dir.rglob("*") if p.is_file()
                    and p.suffix.lower() in IMAGE_EXTENSIONS
                    and not any(part.startswith(".") for part in p.relative_to(source_dir).parts))
    if not images:
        raise ValueError(f"No supported images found in {source_dir}")
    records, seen_hashes, seen_relative = [], set(), set()
    for image_path in images:
        relative = image_path.relative_to(source_dir).as_posix()
        if relative not in provenance:
            raise ValueError(f"Missing provenance entry for {relative}")
        caption_path = image_path.with_suffix(".txt")
        if not caption_path.is_file():
            raise ValueError(f"Missing caption file: {caption_path}")
        caption_body = caption_path.read_text(encoding="utf-8").strip()
        if not caption_body or len(caption_body) > 2000:
            raise ValueError(f"Caption is empty or exceeds 2000 characters: {caption_path}")
        caption = caption_body if caption_body.startswith(trigger_word) else f"{trigger_word}. {caption_body}"
        digest = sha256_file(image_path)
        if digest in seen_hashes:
            raise ValueError(f"Duplicate image content detected: {relative}")
        seen_hashes.add(digest)
        try:
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image)
                image.verify()
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image)
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Unreadable image: {relative}") from exc
        if min(width, height) < min_edge:
            raise ValueError(f"Image {relative} is {width}x{height}; minimum short edge is {min_edge}px. Do not upscale.")
        seen_relative.add(relative)
        rights = provenance[relative]
        records.append(ImageRecord(f"images/{relative}", digest, width, height, caption,
                                   rights["source_url"], rights["creator"], rights["license"], rights["rights_basis"]))
    unused = set(provenance) - seen_relative
    if unused:
        raise ValueError(f"Provenance CSV contains entries without images: {', '.join(sorted(unused)[:10])}")
    if len(records) < 100:
        raise ValueError(f"Only {len(records)} images found. Use a larger, more diverse dataset for a general photo adapter.")
    return records

def write_dataset(source_dir: Path, output_dir: Path, records: list[ImageRecord]) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    with (output_dir / "metadata.jsonl").open("w", encoding="utf-8") as metadata, \
         (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for record in records:
            relative = record.file_name.removeprefix("images/")
            destination = output_dir / "images" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_dir / relative, destination)
            metadata.write(json.dumps({"file_name": record.file_name, "text": record.caption}, ensure_ascii=False) + "\n")
            manifest.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    (output_dir / "PROVENANCE.md").write_text(
        "# Dataset provenance\n\nEach image has source, creator, license and rights basis in manifest.jsonl. "
        "Verify all terms and permissions before training or redistribution.\n", encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trigger-word", default="NUMIPHOTOREAL")
    parser.add_argument("--min-edge", type=int, default=512)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--repo-id", help="Private HF dataset ID, e.g. account/numi-vision-photos.")
    args = parser.parse_args()
    records = scan_dataset(args.source, args.provenance, args.trigger_word, args.min_edge)
    write_dataset(args.source, args.output, records)
    print(f"Validated {len(records)} images. Output: {args.output}")
    if args.push_to_hub:
        if not args.repo_id:
            parser.error("--repo-id is required with --push-to-hub")
        from datasets import load_dataset
        dataset = load_dataset("imagefolder", data_dir=str(args.output), split="train")
        dataset.push_to_hub(args.repo_id, private=True)
        print(f"Uploaded private dataset: https://huggingface.co/datasets/{args.repo_id}")

if __name__ == "__main__":
    main()
