# Model weights

Numi-Vision loads its foundation checkpoint from Hugging Face at runtime:

- Repository: https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
- Architecture: FLUX.2 Klein 4B Base
- License stated by the publisher: Apache 2.0
- Runtime: PyTorch + Hugging Face Diffusers
- Approximate GPU memory stated by the publisher: 13 GB VRAM

Weights are not committed to Git. Diffusers downloads them into the Hugging Face cache on first use.

A future Numination LoRA must be published as a separate adapter with its own training-data provenance, validation results, license and version. Do not put a LoRA in this directory until it has actually been trained and evaluated.
