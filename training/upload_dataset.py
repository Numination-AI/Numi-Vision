#!/usr/bin/env python3
"""Upload an already-reviewed local ImageFolder dataset to a private HF dataset repo."""
from __future__ import annotations
import argparse
from pathlib import Path

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    if not (args.dataset_dir / "metadata.jsonl").is_file() or not (args.dataset_dir / "images").is_dir():
        parser.error("--dataset-dir must contain metadata.jsonl and images/")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    dataset = load_dataset("imagefolder", data_dir=str(args.dataset_dir), split="train")
    if not {"image", "text"}.issubset(dataset.column_names):
        raise ValueError(f"Expected image/text columns; got {dataset.column_names}")
    dataset.push_to_hub(args.repo_id, private=True)
    api = HfApi()
    for name in ("manifest.jsonl", "PROVENANCE.md"):
        path = args.dataset_dir / name
        if path.is_file():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=f"training-metadata/{name}",
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"Add reviewed {name}",
            )
    print(f"Private dataset uploaded: https://huggingface.co/datasets/{args.repo_id}")

if __name__ == "__main__":
    main()
