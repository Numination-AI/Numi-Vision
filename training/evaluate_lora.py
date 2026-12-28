#!/usr/bin/env python3
"""Generate matched base-vs-LoRA comparisons for a trained Numi-Vision adapter."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from diffusers import Flux2KleinPipeline

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--prompts", type=Path, default=Path("training/eval_prompts.txt"))
    parser.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires a CUDA GPU.")
    if not args.adapter.exists():
        raise FileNotFoundError(args.adapter)
    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    if not prompts:
        raise ValueError("No evaluation prompts found.")
    args.output.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    manifest = []
    for index, prompt in enumerate(prompts):
        seed = args.seed + index
        generator = torch.Generator(device="cuda").manual_seed(seed)
        base = pipe(prompt=prompt, width=args.width, height=args.height,
                    num_inference_steps=args.steps, guidance_scale=4.0, generator=generator).images[0]
        base_path = args.output / f"{index:03d}_base.png"
        base.save(base_path)
        pipe.load_lora_weights(str(args.adapter), adapter_name="numi_vision")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        tuned = pipe(prompt=prompt, width=args.width, height=args.height,
                     num_inference_steps=args.steps, guidance_scale=4.0, generator=generator).images[0]
        tuned_path = args.output / f"{index:03d}_numi.png"
        tuned.save(tuned_path)
        pipe.unload_lora_weights()
        manifest.append({"prompt": prompt, "seed": seed,
                         "base_image": base_path.name, "adapter_image": tuned_path.name})
        print(f"[{index + 1}/{len(prompts)}] {prompt[:100]}")
    (args.output / "comparison.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Visual comparison saved to {args.output}")

if __name__ == "__main__":
    main()
