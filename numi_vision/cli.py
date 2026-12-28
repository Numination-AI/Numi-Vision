from __future__ import annotations

import argparse
from pathlib import Path

from .model import NumiImageGenerator
from .prompts import build_generation_prompt
from .settings import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="numi-vision",
        description="Generate a photorealistic image locally with the Numi-Vision PyTorch model.",
    )
    parser.add_argument("prompt", help="Description of the photograph to generate.")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("numi-vision.png"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not (512 <= args.width <= 1536 and 512 <= args.height <= 1536):
        raise SystemExit("Width and height must be between 512 and 1536.")
    if args.width % 16 or args.height % 16:
        raise SystemExit("Width and height must be multiples of 16.")
    if not (8 <= args.steps <= 60):
        raise SystemExit("Steps must be between 8 and 60.")
    if not (0.0 <= args.guidance <= 10.0):
        raise SystemExit("Guidance must be between 0 and 10.")

    settings = Settings.from_env()
    generator = NumiImageGenerator(settings)
    image = generator.generate(
        prompt=build_generation_prompt(args.prompt),
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, format="PNG")
    print(f"Saved image: {args.output.resolve()}")
    print(f"Model: {settings.model_id}")
    print(f"Seed: {args.seed}")


if __name__ == "__main__":
    main()
