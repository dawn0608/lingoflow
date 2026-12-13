"""Pydantic models for the final 8,000-word learning JSONL dataset."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .ipa import is_valid_ipa

Pos = Literal[
    "n.",
    "v.",
    "adj.",
    "adv.",
    "prep.",
    "conj.",
    "pron.",
    "num.",
    "int.",
]

Topic = Literal[
    "daily",
    "travel",
    "work",
    "business",
    "tech",
    "health",
    "education",
    "society",
    "nature",
    "science",
    "culture",
    "emotion",
    "social",
    "law",
    "action",
    "description",
]

Tag = Literal["cet4", "cet6", "ielts", "toefl", "oxford", "travel"]
Level = Literal[1, 2, 3, 4, 5]

CnText = Annotated[str, Field(min_length=1, max_length=32)]
FormText = Annotated[str, Field(pattern=r"^[a-z]{2,25}$")]


class Sense(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pos: Pos
    cn: list[CnText] = Field(min_length=1, max_length=3)

    @field_validator("cn")
    @classmethod
    def _unique_cn(cls, value: list[CnText]) -> list[CnText]:
        if len(value) != len(set(value)):
            raise ValueError("cn meanings within a sense must be unique")
        return value


class Collocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    en: str = Field(min_length=3, max_length=80)
    zh: str = Field(min_length=2, max_length=40)


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")

    en: str = Field(min_length=10, max_length=300)
    zh: str = Field(min_length=4, max_length=160)


class WordEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    word: str = Field(pattern=r"^[a-z]{3,20}$")
    phonetic: str = Field(pattern=r"^/.+/$")
    level: Level
    rank: int = Field(ge=1)
    day: int = Field(ge=1, le=1000)
    topic: Topic
    forms: list[FormText] = Field(default_factory=list, max_length=10)
    lemma: str | None = Field(default=None, pattern=r"^[a-z]{3,20}$")
    senses: list[Sense] = Field(min_length=1, max_length=3)
    collocations: list[Collocation] = Field(min_length=2, max_length=3)
    example: Example
    tags: list[Tag] = Field(default_factory=list)

    @field_validator("phonetic")
    @classmethod
    def _valid_ipa(cls, value: str) -> str:
        if not is_valid_ipa(value):
            raise ValueError(f"phonetic is not clean standard IPA: {value}")
        return value

    @field_validator("tags")
    @classmethod
    def _unique_tags(cls, value: list[Tag]) -> list[Tag]:
        if len(value) != len(set(value)):
            raise ValueError("tags must be unique")
        return value

    @field_validator("senses")
    @classmethod
    def _unique_pos(cls, value: list[Sense]) -> list[Sense]:
        poses = [sense.pos for sense in value]
        if len(poses) != len(set(poses)):
            raise ValueError("senses pos must be unique")
        return value

    @field_validator("forms")
    @classmethod
    def _unique_forms(cls, value: list[FormText]) -> list[FormText]:
        if len(value) != len(set(value)):
            raise ValueError("forms must be unique")
        return value

    @model_validator(mode="after")
    def _cross_field_checks(self) -> WordEntry:
        if self.word in self.forms:
            raise ValueError("forms should not repeat the base word itself")
        if self.lemma is not None and self.lemma == self.word:
            raise ValueError("lemma must differ from word")
        return self
