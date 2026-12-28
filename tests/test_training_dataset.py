from __future__ import annotations
import csv
from pathlib import Path
import pytest
from PIL import Image
from training.prepare_dataset import scan_dataset

def make_dataset(root: Path, count: int = 100) -> tuple[Path, Path]:
    source = root / "source"
    source.mkdir()
    provenance = root / "provenance.csv"
    with provenance.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "source_url", "creator", "license", "rights_basis"])
        writer.writeheader()
        for index in range(count):
            name = f"photo-{index:03}.png"
            Image.new("RGB", (640, 640), (index % 255, 40, 80)).save(source / name)
            (source / f"photo-{index:03}.txt").write_text(f"Documentary photograph of scene {index}.", encoding="utf-8")
            writer.writerow({"path": name, "source_url": f"https://example.test/{index}",
                             "creator": "Test Creator", "license": "CC0 test fixture",
                             "rights_basis": "public-domain"})
    return source, provenance

def test_scan_dataset_adds_trigger_and_dimensions(tmp_path: Path) -> None:
    source, provenance = make_dataset(tmp_path)
    records = scan_dataset(source, provenance, "NUMIPHOTOREAL")
    assert len(records) == 100
    assert records[0].caption.startswith("NUMIPHOTOREAL.")
    assert records[0].width == 640

def test_scan_dataset_rejects_missing_caption(tmp_path: Path) -> None:
    source, provenance = make_dataset(tmp_path)
    (source / "photo-000.txt").unlink()
    with pytest.raises(ValueError, match="Missing caption"):
        scan_dataset(source, provenance, "NUMIPHOTOREAL")

def test_scan_dataset_rejects_missing_provenance(tmp_path: Path) -> None:
    source, provenance = make_dataset(tmp_path)
    with provenance.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with provenance.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows[1:])
    with pytest.raises(ValueError, match="Missing provenance"):
        scan_dataset(source, provenance, "NUMIPHOTOREAL")

def test_scan_dataset_rejects_low_resolution(tmp_path: Path) -> None:
    source, provenance = make_dataset(tmp_path)
    Image.new("RGB", (320, 320), "white").save(source / "photo-000.png")
    with pytest.raises(ValueError, match="minimum short edge"):
        scan_dataset(source, provenance, "NUMIPHOTOREAL")
