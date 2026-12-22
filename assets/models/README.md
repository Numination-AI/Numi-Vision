# Local model checkpoints

Numi-Vision loads weights from a directory provided with `NUMI_VISION_MODEL_DIR`. It never downloads checkpoints.

The first neural backend targets Candle's SigLIP model implementation and expects:

- `config.json`: SigLIP config with `text_config` and `vision_config`.
- `tokenizer.json`: the matching tokenizer for that checkpoint.
- `model.safetensors`, or `model.safetensors.index.json` plus all referenced shards.

Example layout:

```text
assets/models/
└── siglip/
    ├── config.json
    ├── tokenizer.json
    ├── model.safetensors
    └── preprocessor_config.json
```

Image preprocessing uses a shortest-edge resize, center crop, RGB channel order, and default normalization mean/std of 0.5. Verify these values against the chosen checkpoint's processor metadata before evaluating it.

Large checkpoint files are excluded from Git. No token or hosted inference credential is required at runtime.
