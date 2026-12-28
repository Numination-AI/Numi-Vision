from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    width: int = Field(default=1024, ge=512, le=1536, multiple_of=16)
    height: int = Field(default=1024, ge=512, le=1536, multiple_of=16)
    num_inference_steps: int = Field(default=50, ge=4, le=60)
    guidance_scale: float = Field(default=4.0, ge=0.0, le=10.0)
    seed: int | None = Field(default=None, ge=0, le=9_223_372_036_854_775_807)
    n: int = Field(default=1, ge=1, le=2)
    response_format: Literal["url", "b64_json"] = "url"

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value


class GeneratedImage(BaseModel):
    id: str
    url: str | None = None
    b64_json: str | None = None
    width: int
    height: int
    seed: int


class GenerationResponse(BaseModel):
    created: int
    model: str
    data: list[GeneratedImage]
