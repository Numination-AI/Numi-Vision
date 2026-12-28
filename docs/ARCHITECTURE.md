# Numi-Vision architecture

Numi-Vision is a Python/PyTorch text-to-image generator. Its purpose is to create photorealistic PNG images from user prompts.

## Inference stack

1. FastAPI receives and validates a generation request.
2. Prompt construction steers the requested scene toward photographic rendering without replacing the user's subject.
3. PyTorch loads the local FLUX.2 [klein] 4B Base checkpoint through Diffusers.
4. The diffusion transformer generates an image on a CUDA GPU. Model CPU offload can move inactive components to host RAM.
5. Pillow stores the generated RGB result as a PNG.
6. The API returns the generated image ID, URL, dimensions and seed.

## Foundation checkpoint and ownership

The foundation checkpoint is published by Black Forest Labs at https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B under Apache 2.0. Numi-Vision's Python runtime and service code are the Numination integration layer. The checkpoint weights are fetched and cached at runtime; they are not copied into this repository.

A future Numi-Vision LoRA is a separate trained artifact. It must have a documented dataset, provenance and license, training configuration, validation images and a distinct model revision. Until that work is completed, do not claim custom Numi-trained weights.

## Backend boundary

The Numination application never holds the Vision service key and never calls the GPU host directly. The Numination backend checks authentication/credits, selects a healthy GPU region, calls the private generation endpoint, fetches the PNG and stores it in application object storage. It then returns an app-facing URL to the client.

## Capacity

One Python process handles one generation at a time and returns HTTP 429 when the GPU worker is occupied. Scale throughput by deploying additional independent GPU workers and routing requests from the backend. Do not create unbounded parallel inference requests on one GPU.
