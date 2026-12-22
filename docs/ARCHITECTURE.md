# Numi-Vision architecture

## Purpose

Numi-Vision is the image model in the Numination model family. It is a Rust application, not a proxy to a hosted inference API.

The first neural task is image-to-text-label similarity using a local SigLIP checkpoint. It accepts a caller-provided list of candidate labels, embeds the image and each text candidate, and returns independent sigmoid scores sorted by relevance. Those scores are ranking signals, not calibrated probabilities.

## Runtime layers

- `vision/image.rs`: bounded local image decoding and pixel statistics.
- `model/inference.rs`: stable backend contract shared by the API.
- `model/candle_siglip.rs`: local Safetensors loading, tokenizer, image preprocessing, and SigLIP forward pass.
- `api.rs`: Axum routes and request validation.
- `main.rs`: environment configuration and optional local checkpoint loading.

## Current capabilities

- PNG, JPEG, and WebP input.
- Image size and pixel-budget validation.
- Average RGB and brightness/contrast measurements without neural weights.
- SigLIP text-image similarity when a compatible local checkpoint is installed.
- CPU inference in the first backend.

## Not implemented yet

- OCR and document layout extraction.
- Open-vocabulary object detection and bounding boxes.
- Image captioning and free-form visual question answering.
- Video frame sampling, temporal reasoning, and audio-video alignment.
- Segmentation, depth estimation, and region-level grounding.
- GPU device selection and quantized checkpoints.

Do not label pixel measurements as object recognition. Do not report neural inference as available unless the checkpoint has loaded successfully.

## Local-only policy

- No `reqwest`, HTTP model providers, hosted inference, or automatic model downloads.
- All weights and tokenizer assets are resolved from a local directory.
- The API starts without weights for health and pixel-inspection routes; semantic classification returns `503 model_not_loaded`.
- Image data remains in the running process and is not forwarded to an external service.
