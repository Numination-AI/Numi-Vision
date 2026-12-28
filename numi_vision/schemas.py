from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    width: int = Field(default=1024, ge=512, le=1536, multiple_of=16)
    height: int = Field(default=1024, ge=512, le=1536, multiple_of=16)
    num_inference_steps: int = Field(default=50, ge=8, le=60)
    guidance_scale: float = Field(default=4.0, ge=0.0, le=10.0)
    seed: int = Field(default=0, ge=0, le=9_223_372_036_854_775_807)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt must contain text")
        return cleaned


class GeneratedImage(BaseModel):
    id: str
    url: str
    width: int
    height: int
    seed: int


class GenerationResponse(BaseModel):
    created: int
    model: str
    data: list[GeneratedImage]
