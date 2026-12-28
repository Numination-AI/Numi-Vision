# Numi-Vision image generation architecture

## Components

- **Numination app:** submits a prompt and displays the result. It does not load weights or talk directly to the GPU host.
- **Numination backend:** authenticates the user, enforces plan limits/credits, selects a healthy generation region, calls Numi-Vision using a server-side bearer secret, and copies the returned image into the application's object storage.
- **Numi-Vision Python service:** FastAPI server, request validation, generation admission control, image storage and response serialization.
- **FLUX.2 [klein] 4B Base:** external open-weight foundation checkpoint loaded by Diffusers on the GPU server. It is not a Numi-trained checkpoint.
- **Rust Numi-Vision service:** remains a separate image-understanding runtime. It is not part of the text-to-image inference path.

## Request sequence

~~~mermaid
sequenceDiagram
    participant App as Numination App
    participant Backend as Numination Backend
    participant Vision as Numi-Vision GPU API
    participant Model as FLUX.2 klein Base
    participant Storage as App Object Storage

    App->>Backend: prompt + generation options
    Backend->>Backend: authenticate, credits, region selection
    Backend->>Vision: POST /v1/images/generations + bearer secret
    Vision->>Model: prompt, dimensions, steps, seed
    Model-->>Vision: generated image
    Vision-->>Backend: image URL + seed + dimensions
    Backend->>Vision: GET /v1/images/{id} + bearer secret
    Vision-->>Backend: PNG bytes
    Backend->>Storage: upload generated image
    Storage-->>Backend: app-facing image URL
    Backend-->>App: image URL + generation metadata
    App->>App: display image
~~~

## Operational rules

- Do not place the Vision API key in client apps. It belongs only in the backend secret store.
- Deploy a GPU service in each region that has suitable hardware; the backend chooses a healthy region. A single GPU process handles one generation at a time and returns \`429\` for overlapping requests. Horizontal scale comes from multiple independently provisioned GPU workers, not from spawning unlimited concurrent pipelines on one GPU.
- The Python service stores temporary PNG files. Production deployment needs a retention/cleanup policy and persistent disk sized for expected output volume.
- Keep the base checkpoint and any future LoRA adapter separate. Version, evaluate and publish adapters independently; do not label the base checkpoint as a Numi-trained model.
- The initial service does not include user billing, regional routing, durable job orchestration, content moderation or a distributed queue. Those belong in the Numination backend and deployment layer.
