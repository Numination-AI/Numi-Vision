from __future__ import annotations


_PHOTOGRAPHIC_RENDERING = (
    "Photorealistic photograph, authentic real-world materials and textures, "
    "physically plausible natural or studio lighting, realistic optical depth of field, "
    "balanced exposure, natural color response, fine photographic detail."
)


def build_generation_prompt(user_prompt: str) -> str:
    """Keep the user's requested scene and steer rendering toward photography."""
    prompt = user_prompt.strip()
    if not prompt:
        raise ValueError("The image prompt must not be blank.")
    return f"{prompt}\n\nPhotographic rendering: {_PHOTOGRAPHIC_RENDERING}"
