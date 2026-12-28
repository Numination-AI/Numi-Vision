# Deployment and API contract

## Install

First install the CUDA-enabled PyTorch build that matches the host's NVIDIA driver using https://pytorch.org/get-started/locally/. PyTorch is intentionally not pinned by this package so its CUDA build is not silently replaced. Then install Numi-Vision:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gpu]"
~~~

The selected FLUX.2 [klein] 4B Base checkpoint is approximately 13 GB VRAM according to its model card. Actual memory use depends on precision, resolution and offload.

## Run

~~~bash
export NUMI_VISION_HOST=0.0.0.0
export NUMI_VISION_PORT=9780
export NUMI_VISION_API_KEY="replace-with-a-long-random-secret"
export NUMI_VISION_OUTPUT_DIR=/var/lib/numi-vision/generated
export NUMI_VISION_CACHE_DIR=/var/cache/numi-vision
uvicorn numi_vision.api:app --host "$NUMI_VISION_HOST" --port "$NUMI_VISION_PORT"
~~~

If the server binds to a non-loopback address, protected routes reject requests until NUMI_VISION_API_KEY is configured. Put that secret only in the Numination backend's secret manager.

## Request

POST /v1/images/generations

Headers:

~~~text
Authorization: Bearer YOUR_SERVER_SECRET
Content-Type: application/json
~~~

Body:

~~~json
{
  "prompt": "Photorealistic editorial photograph of a classic car parked beside a coastal road at golden hour",
  "width": 1024,
  "height": 1024,
  "num_inference_steps": 50,
  "guidance_scale": 4.0,
  "seed": 12345
}
~~~

Response:

~~~json
{
  "created": 1798470000,
  "model": "numi-vision",
  "data": [
    {
      "id": "32-character-image-id",
      "url": "https://vision.example.com/v1/images/32-character-image-id",
      "width": 1024,
      "height": 1024,
      "seed": 12345
    }
  ]
}
~~~

The backend fetches the URL with the same bearer token, uploads the PNG to application object storage and gives the client a stable application URL. Do not expose this service's URL or shared key to clients.

## Operations

- GET /health returns basic process/model-loaded state.
- GET /v1/models returns the service model identifier.
- GET /v1/images/{image_id} returns a stored PNG.
- Image output is stored on local disk in this initial implementation. Production needs retention/cleanup and durable storage.
- One worker accepts one generation at a time; concurrent calls receive HTTP 429 with Retry-After.
- Health checks do not load the model. The first generation request loads and caches weights.
