"""Pydantic models for the final JSONL dataset."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Pos = Literal[
    "n.",
    "v.",
    "vt.",
    "vi.",
    "adj.",
    "adv.",
    "prep.",
    "conj.",
    "pron.",
    "num.",
    "art.",
    "int.",
    "aux.",
    "abbr.",
]
Tag = Literal["cet4", "cet6", "ielts", "toefl", "travel", "general"]
Source = Literal["tatoeba", "deepseek"]

CnText = Annotated[str, Field(min_length=1, max_length=60)]


class Sense(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pos: Pos
    cn: list[CnText] = Field(min_length=1, max_length=3)


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")

    en: str = Field(min_length=5, max_length=400)
    zh: str = Field(min_length=2, max_length=200)
    source: Source
    source_id: str | None = None

    @model_validator(mode="after")
    def _tatoeba_source_id(self) -> Example:
        if self.source == "tatoeba" and not self.source_id:
            raise ValueError("tatoeba example requires source_id")
        return self


class WordEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    word: str = Field(pattern=r"^[a-z]{3,20}$")
    phonetic: str = Field(pattern=r"^/.+/$")
    senses: list[Sense] = Field(min_length=1, max_length=3)
    example: Example
    tags: list[Tag] = Field(min_length=1)

    @field_validator("tags")
    @classmethod
    def _unique_tags(cls, value: list[Tag]) -> list[Tag]:
        if len(value) != len(set(value)):
            raise ValueError("tags must be unique")
        return value
