# Numi-Vision Python generation service

For a ready-to-run Google Colab with PyTorch generation and optional LoRA training, open [Numi_Vision_Colab.ipynb](https://colab.research.google.com/github/Numination-AI/Numi-Vision/blob/main/notebooks/Numi_Vision_Colab.ipynb).

This service turns text prompts into images using \`black-forest-labs/FLUX.2-klein-base-4B\`. It is a separate GPU service; the existing Rust service remains responsible for local image inspection and SigLIP image/text similarity.

## Hardware

The selected 4B Base checkpoint is an undistilled foundation model intended for customization and LoRA fine-tuning. Its model card describes approximately 13 GB of GPU memory for the Klein family. Actual memory use depends on resolution, dtype, offloading and software versions. A CUDA-capable NVIDIA GPU is required by this initial runtime; CPU-only generation is not supported.

## Install

Use Python 3.11 or newer. Install a PyTorch build matching the server's NVIDIA driver/CUDA environment using the official PyTorch installation selector, then install this package:

~~~bash
cd python
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[gpu,dev]'
~~~

The Diffusers dependency is installed from its upstream Git repository because \`Flux2KleinPipeline\` support may be newer than the latest PyPI release. The checkpoint is downloaded from Hugging Face on first generation and cached outside Git. Never commit model weights, tokens or generated user images.

## Run locally

~~~bash
cd python
NUMI_VISION_HOST=127.0.0.1 \\
NUMI_VISION_PORT=9780 \\
uvicorn numi_vision.api:app --host 127.0.0.1 --port 9780
~~~

The pipeline loads lazily on the first generation request. \`/health\` and \`/v1/models\` do not download weights.

## Production environment

Set these variables on the GPU server:

~~~bash
NUMI_VISION_HOST=0.0.0.0
NUMI_VISION_PORT=9780
NUMI_VISION_API_KEY=replace-with-a-long-random-secret
NUMI_VISION_PUBLIC_BASE_URL=https://vision.your-domain.example
NUMI_VISION_OUTPUT_DIR=/var/lib/numi-vision/generated
NUMI_VISION_CACHE_DIR=/var/cache/numi-vision/huggingface
NUMI_VISION_CPU_OFFLOAD=true
~~~

A non-loopback bind address is rejected by protected generation routes unless \`NUMI_VISION_API_KEY\` is configured. Keep this key only in the Numination backend's secret store; never embed it in Android, iOS, desktop or web clients. The output route requires the same bearer key as generation.

## API

\`POST /v1/images/generations\`

~~~json
{
  "prompt": "A photorealistic editorial photograph of a tropical coastline at sunrise, natural light, detailed water texture",
  "width": 1024,
  "height": 1024,
  "num_inference_steps": 50,
  "guidance_scale": 4.0,
  "seed": 12345,
  "n": 1,
  "response_format": "url"
}
~~~

Send \`Authorization: Bearer $NUMI_VISION_API_KEY\`. \`response_format\` can be \`url\` or \`b64_json\`. The returned URL points to \`GET /v1/images/{image_id}\`, which is also protected by the bearer key. Supported dimensions are 512–1536 pixels in multiples of 16; one GPU worker accepts one generation at a time and rejects overlapping work with HTTP 429 rather than silently building an unbounded queue.

## Intended Numination request path

1. The app sends the prompt to the existing Numination backend.
2. The backend authenticates the user, checks plan/credits and calls this GPU service with its server-side secret.
3. Numi-Vision generates the image and returns an authenticated image URL (or Base64 when requested).
4. The backend fetches the image, stores it in the configured object storage, and returns the app-facing image URL and generation metadata.
5. The app displays the URL returned by the Numination backend. The app never calls the GPU server with a shared secret.

See \`../docs/IMAGE_GENERATION.md\` for the service boundary and deployment notes.
