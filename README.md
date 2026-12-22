# Numi-Vision

Numination local vision model, implemented in Rust.

Numi-Vision is the third model component in the Numination model family. It is a local-first image and text-image understanding runtime built around Candle's SigLIP implementation.

## Current scope

- Local image decoding and bounded preprocessing.
- Local SigLIP checkpoint loading from Safetensors.
- Text-image similarity for caller-provided labels.
- CPU inference by default; no hosted inference fallback.
- Axum API for health, model metadata, image inspection, and classification.
- Explicit errors when semantic weights are not installed.

This initial release does **not** claim OCR, object detection, image captioning, document understanding, video, or real-time camera support.

## Build

```bash
cargo check --workspace --all-targets --all-features
cargo test --workspace --all-targets --all-features
```

## Run the API

Without weights, the API starts for health and pixel inspection. Semantic classification returns `503 model_not_loaded`.

```bash
cargo run --release
```

With a compatible local SigLIP checkpoint directory:

```bash
NUMI_VISION_MODEL_DIR=./assets/models/siglip \
  cargo run --release --features candle-engine
```

The checkpoint directory must contain `config.json`, `tokenizer.json`, and `model.safetensors` or `model.safetensors.index.json` plus its referenced shards.

Default address: `127.0.0.1:9767`.

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/vision/inspect`
- `POST /v1/vision/classify`

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [assets/models/README.md](assets/models/README.md).

## Runtime policy

Numi-Vision never downloads model weights or sends image data to a hosted inference provider. Checkpoints must be supplied locally by the operator.