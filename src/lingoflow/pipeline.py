"""Merge enriched words, schedule 1,000 daily 8-word sets, and write final JSONL."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from .config import ECDICT_PATH, IPA_DICT_PATH, TOKEN_RE, WORDS_PER_DAY
from .ecdict import sha256_file, simple_forms
from .llm import EnrichedWord
from .schedule import SchedulableItem, schedule_days
from .schema import Level, Tag, WordEntry
from .selection import Candidate


class BuildError(RuntimeError):
    """Not enough valid enriched entries to produce the requested dataset."""


@dataclass(slots=True)
class BuildResult:
    entries: list[WordEntry]
    stats: dict[str, object]
    schedule_stats: dict[str, object]


def allowed_forms(candidate: Candidate) -> set[str]:
    return set(candidate.forms) | {candidate.word} | simple_forms(candidate.word)


def example_contains_word(candidate: Candidate, enriched: EnrichedWord) -> bool:
    tokens = set(TOKEN_RE.findall(enriched.example.en.lower()))
    return bool(tokens & allowed_forms(candidate))


def build_dataset(
    selected: list[Candidate],
    reserve: list[Candidate],
    enriched_map: dict[str, EnrichedWord],
    *,
    expect: int = 8000,
    words_per_day: int = WORDS_PER_DAY,
) -> BuildResult:
    if expect <= 0 or expect % words_per_day != 0:
        raise BuildError(f"目标词数 {expect} 必须是每日词数 {words_per_day} 的正整数倍")

    chosen: list[tuple[Candidate, EnrichedWord]] = []
    used_words: set[str] = set()
    used_en: set[str] = set()
    used_zh: set[str] = set()
    skipped_missing = 0
    skipped_invalid = 0
    skipped_duplicate = 0
    selected_used = 0
    reserve_used = 0

    def add(candidate: Candidate, *, from_reserve: bool) -> bool:
        nonlocal skipped_missing, skipped_invalid, skipped_duplicate
        nonlocal selected_used, reserve_used
        if len(chosen) >= expect or candidate.word in used_words:
            return False
        enriched = enriched_map.get(candidate.word)
        if enriched is None:
            skipped_missing += 1
            return False
        if not example_contains_word(candidate, enriched):
            skipped_invalid += 1
            return False
        if enriched.example.en in used_en or enriched.example.zh in used_zh:
            skipped_duplicate += 1
            return False
        chosen.append((candidate, enriched))
        used_words.add(candidate.word)
        used_en.add(enriched.example.en)
        used_zh.add(enriched.example.zh)
        if from_reserve:
            reserve_used += 1
        else:
            selected_used += 1
        return True

    for candidate in selected:
        if len(chosen) >= expect:
            break
        add(candidate, from_reserve=False)
    if len(chosen) < expect:
        for candidate in reserve:
            if len(chosen) >= expect:
                break
            add(candidate, from_reserve=True)

    if len(chosen) != expect:
        raise BuildError(
            f"只构建出 {len(chosen)} 条有效数据，目标 {expect} 条；"
            f"selected_used={selected_used}, reserve_used={reserve_used}, "
            f"missing={skipped_missing}, invalid={skipped_invalid}, "
            f"duplicate={skipped_duplicate}"
        )

    final_word_set = {cand.word for cand, _ in chosen}
    schedulables = [
        SchedulableItem(
            word=cand.word,
            level=cand.level,
            rank=cand.rank,
            topic=enriched.topic,
            scene=enriched.scene,
            primary_pos=enriched.senses[0].pos,
            lemma=cand.lemma if (cand.lemma and cand.lemma in final_word_set) else None,
        )
        for cand, enriched in chosen
    ]
    schedule_result = schedule_days(schedulables, words_per_day=words_per_day)

    entries: list[WordEntry] = []
    for cand, enriched in chosen:
        lemma = cand.lemma if (cand.lemma and cand.lemma in final_word_set) else None
        forms_list = sorted(form for form in cand.forms if form != cand.word)[:10]
        entry = WordEntry(
            word=cand.word,
            phonetic=enriched.phonetic,
            level=cast(Level, cand.level),
            rank=max(1, cand.rank),
            day=schedule_result.day_by_word[cand.word],
            topic=enriched.topic,
            forms=forms_list,
            lemma=lemma,
            senses=list(enriched.senses),
            collocations=list(enriched.collocations),
            example=enriched.example,
            tags=cast(list[Tag], sorted(cand.tags)),
        )
        entries.append(entry)

    # Sort by (day, rank, word) so frontends can slice 8 words per day directly.
    entries.sort(key=lambda entry: (entry.day, entry.rank, entry.word))

    tag_counts = Counter(tag for entry in entries for tag in entry.tags)
    topic_counts = Counter(entry.topic for entry in entries)
    level_counts = Counter(entry.level for entry in entries)
    the_starters = sum(1 for entry in entries if entry.example.en.startswith("The "))
    stats: dict[str, object] = {
        "total": len(entries),
        "selected_used": selected_used,
        "reserve_used": reserve_used,
        "skipped_missing": skipped_missing,
        "skipped_invalid": skipped_invalid,
        "skipped_duplicate": skipped_duplicate,
        "level_counts": {str(lvl): level_counts.get(lvl, 0) for lvl in range(1, 6)},
        "topic_counts": dict(sorted(topic_counts.items())),
        "tag_counts": dict(sorted(tag_counts.items())),
        "lemma_links": sum(1 for entry in entries if entry.lemma is not None),
        "the_starter_ratio": round(the_starters / len(entries), 4),
    }
    return BuildResult(entries=entries, stats=stats, schedule_stats=schedule_result.stats)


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
    schedule_stats: dict[str, object],
    selection_stats: dict[str, object] | None,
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
        "days": len({entry.day for entry in entries}),
        "words_per_day": WORDS_PER_DAY,
        "model": model,
        "prompt_sha256": prompt_hash,
        "sources_sha256": source_hashes,
        "build_stats": build_stats,
        "schedule_stats": schedule_stats,
        "selection_stats": selection_stats,
        "llm_usage": llm_usage,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def default_source_paths() -> list[Path]:
    return [ECDICT_PATH, IPA_DICT_PATH]
