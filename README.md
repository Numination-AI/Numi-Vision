# Numi-Vision

Numi-Vision is the image component in the Numination model family. It contains two independent services:

- **Rust image understanding:** local image inspection and SigLIP image/text similarity through Candle.
- **Python image generation:** a FastAPI GPU service using the open-weight \`black-forest-labs/FLUX.2-klein-base-4B\` foundation checkpoint through Diffusers.

The Python service generates images from text prompts. The Numination backend calls it, retrieves the generated PNG, stores it in application storage and returns an app-facing URL. Client applications never receive the Vision service secret or call the GPU host directly.

## Repository areas

- \`src/\`: existing Rust image-understanding runtime and Axum API.
- \`python/\`: Python text-to-image API, model runtime, tests and dataset validation tools.
- \`docs/\`: architecture and service-boundary documentation.
- \`assets/models/\`: documentation for local Rust vision checkpoints. Large model weights are not committed.

## Google Colab

Open the [Numi-Vision Colab notebook](https://colab.research.google.com/github/Numination-AI/Numi-Vision/blob/main/notebooks/Numi_Vision_Colab.ipynb) for PyTorch image generation and optional LoRA fine-tuning.

## Rust image-understanding API

~~~bash
cargo check --workspace --all-targets --all-features
cargo test --workspace --all-targets --all-features
cargo run --release
~~~

Default address: \`127.0.0.1:9767\`. Semantic classification requires a compatible local SigLIP checkpoint and the \`candle-engine\` feature.

## Python image-generation API

See [python/README.md](python/README.md) for GPU setup, environment variables, request examples and deployment requirements. Default address: \`127.0.0.1:9780\`.

The first generation request downloads the configured FLUX.2 [klein] Base checkpoint into the Hugging Face cache if it is not already present. No model weights or generated images are stored in Git.

## Training status

The inference service uses the upstream FLUX.2 [klein] 4B Base checkpoint. Numi-Vision does not yet contain a trained Numi adapter. The initial training-data format and validator are documented in \`python/training/README.md\`; a LoRA training run must be implemented, evaluated and published separately before claiming custom model training.
