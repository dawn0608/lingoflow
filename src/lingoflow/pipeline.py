"""Merge examples into the final 8000-word dataset and write metadata."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from .config import (
    ECDICT_PATH,
    TATOEBA_CMN_SENTENCES,
    TATOEBA_ENG_SENTENCES,
    TATOEBA_LINKS,
    TOKEN_RE,
)
from .ecdict import sha256_file
from .schema import Example, Pos, Sense, Tag, WordEntry
from .selection import Candidate
from .senses import Sense as ParsedSense
from .tatoeba import simple_forms


class BuildError(RuntimeError):
    """Not enough valid entries to produce the requested dataset."""


@dataclass(slots=True)
class BuildResult:
    entries: list[WordEntry]
    stats: dict[str, object]


def allowed_forms(candidate: Candidate) -> set[str]:
    forms = set(candidate.forms)
    if len(forms) <= 1:
        forms |= simple_forms(candidate.word)
    forms.add(candidate.word)
    return forms


def example_contains_word(candidate: Candidate, example: Example) -> bool:
    tokens = set(TOKEN_RE.findall(example.en.lower()))
    return bool(tokens & allowed_forms(candidate))


_ASCII_RE = re.compile(r"[A-Za-z]")


def _clean_senses(senses: tuple[ParsedSense, ...]) -> list[Sense]:
    cleaned: list[Sense] = []
    for sense in senses:
        values = [value for value in sense.cn if not _ASCII_RE.search(value)]
        if values:
            cleaned.append(Sense(pos=cast(Pos, sense.pos), cn=values))
    return cleaned


def make_entry(candidate: Candidate, example: Example) -> WordEntry:
    senses = _clean_senses(candidate.senses)
    if not senses:
        raise ValueError(f"{candidate.word}: no clean Chinese senses")
    return WordEntry(
        word=candidate.word,
        phonetic=candidate.phonetic,
        senses=senses,
        example=example,
        tags=cast(list[Tag], sorted(candidate.tags)),
    )


def build_dataset(
    selected: list[Candidate],
    reserve: list[Candidate],
    tatoeba_examples: dict[str, Example],
    generated_examples: dict[str, Example],
    *,
    expect: int = 8000,
    prefer_tatoeba: bool = False,
) -> BuildResult:
    if prefer_tatoeba:
        available: dict[str, Example] = dict(tatoeba_examples)
        for word, example in generated_examples.items():
            available.setdefault(word, example)
    else:
        available = dict(generated_examples)
        for word, example in tatoeba_examples.items():
            available.setdefault(word, example)

    entries: list[WordEntry] = []
    used_words: set[str] = set()
    used_sentences: set[str] = set()
    skipped_missing = 0
    skipped_invalid = 0
    skipped_duplicate = 0
    selected_used = 0
    reserve_used = 0

    def add(candidate: Candidate, *, from_reserve: bool) -> bool:
        nonlocal skipped_missing, skipped_invalid, skipped_duplicate
        nonlocal selected_used, reserve_used
        if len(entries) >= expect or candidate.word in used_words:
            return False
        example = available.get(candidate.word)
        if example is None:
            skipped_missing += 1
            return False
        if not example_contains_word(candidate, example):
            skipped_invalid += 1
            return False
        if example.en in used_sentences:
            skipped_duplicate += 1
            return False
        try:
            entry = make_entry(candidate, example)
        except ValueError:
            skipped_invalid += 1
            return False
        entries.append(entry)
        used_words.add(candidate.word)
        used_sentences.add(example.en)
        if from_reserve:
            reserve_used += 1
        else:
            selected_used += 1
        return True

    for candidate in selected:
        if len(entries) >= expect:
            break
        add(candidate, from_reserve=False)
    if len(entries) < expect:
        for candidate in reserve:
            if len(entries) >= expect:
                break
            add(candidate, from_reserve=True)

    if len(entries) != expect:
        raise BuildError(
            f"只构建出 {len(entries)} 条有效数据，目标 {expect} 条；"
            f"selected_used={selected_used}, reserve_used={reserve_used}, "
            f"missing={skipped_missing}, invalid={skipped_invalid}, "
            f"duplicate={skipped_duplicate}"
        )

    entries.sort(key=lambda entry: entry.word)
    tag_counts = Counter(tag for entry in entries for tag in entry.tags)
    source_counts = Counter(entry.example.source for entry in entries)
    stats: dict[str, object] = {
        "total": len(entries),
        "selected_used": selected_used,
        "reserve_used": reserve_used,
        "skipped_missing": skipped_missing,
        "skipped_invalid": skipped_invalid,
        "skipped_duplicate": skipped_duplicate,
        "tag_counts": dict(sorted(tag_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
    }
    return BuildResult(entries=entries, stats=stats)


def write_final_dataset(path: Path, entries: list[WordEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.model_dump(exclude_none=True), ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_meta(
    path: Path,
    *,
    entries: list[WordEntry],
    build_stats: dict[str, object],
    selection_stats: dict[str, object] | None,
    tatoeba_stats: dict[str, object] | None,
    llm_usage: dict[str, object] | None,
    model: str,
    prompt_hash: str | None,
    source_paths: list[Path],
) -> None:
    source_hashes: dict[str, str] = {}
    for source in source_paths:
        if source.exists():
            source_hashes[source.name] = sha256_file(source)
    meta = {
        "generated_at": datetime.now(UTC).isoformat(),
        "word_count": len(entries),
        "model": model,
        "prompt_sha256": prompt_hash,
        "sources_sha256": source_hashes,
        "build_stats": build_stats,
        "selection_stats": selection_stats,
        "tatoeba_stats": tatoeba_stats,
        "llm_usage": llm_usage,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def default_source_paths() -> list[Path]:
    return [
        ECDICT_PATH,
        TATOEBA_CMN_SENTENCES,
        TATOEBA_LINKS,
        TATOEBA_ENG_SENTENCES,
    ]
