"""Combine Tatoeba examples with DeepSeek generation for missing words."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

from .config import (
    GENERATED_DIR,
    LLM_BATCH_SIZE,
    LLM_CONCURRENCY,
    PROMPT_PATH,
    TATOEBA_EXAMPLES_PATH,
)
from .llm import Usage, generate_examples, load_prompt, prompt_sha256
from .schema import Example
from .selection import Candidate
from .tatoeba import read_examples


def missing_words(
    candidates: Sequence[Candidate], tatoeba_examples: dict[str, Example]
) -> list[Candidate]:
    return [candidate for candidate in candidates if candidate.word not in tatoeba_examples]


def run_generation(
    candidates: Sequence[Candidate],
    *,
    tatoeba_path: Path = TATOEBA_EXAMPLES_PATH,
    generated_dir: Path = GENERATED_DIR,
    prompt_path: Path = PROMPT_PATH,
    concurrency: int = LLM_CONCURRENCY,
    batch_size: int = LLM_BATCH_SIZE,
    limit: int | None = None,
    no_tatoeba: bool = False,
) -> tuple[dict[str, Example], list[str], Usage, str]:
    tatoeba_examples = {} if no_tatoeba else read_examples(tatoeba_path)
    candidate_words = {candidate.word for candidate in candidates}
    tatoeba_examples = {
        word: example for word, example in tatoeba_examples.items() if word in candidate_words
    }
    pending = missing_words(candidates, tatoeba_examples)
    prompt_template = load_prompt(prompt_path)
    generated, failures, usage = asyncio.run(
        generate_examples(
            pending,
            prompt_template,
            generated_dir,
            concurrency=concurrency,
            batch_size=batch_size,
            limit=limit,
        )
    )
    combined = dict(tatoeba_examples)
    for word, example in generated.items():
        combined.setdefault(word, example)
    return combined, failures, usage, prompt_sha256(prompt_path)
