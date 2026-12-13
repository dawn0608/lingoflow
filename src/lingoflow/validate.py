"""Validate the final 8,000-word learning JSONL dataset."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from .config import (
    CJK_RE,
    EXTRA_EXCLUDED_WORDS,
    MIN_TAG_COUNTS,
    SENSITIVE_WORDS,
    STOPWORDS,
    TOKEN_RE,
    WORDS_PER_DAY,
)
from .ecdict import simple_forms
from .ipa import is_valid_ipa
from .schema import WordEntry


@dataclass(slots=True)
class ValidationReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    stats: dict[str, object]


def _allowed_tokens(entry: WordEntry) -> set[str]:
    return set(entry.forms) | {entry.word} | simple_forms(entry.word)


def validate_dataset(
    path: Path,
    *,
    expect: int = 8000,
    words_per_day: int = WORDS_PER_DAY,
) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    entries: list[WordEntry] = []

    if not path.exists():
        return ValidationReport(
            ok=False,
            errors=[f"文件不存在: {path}"],
            warnings=[],
            stats={},
        )

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                errors.append(f"第 {line_number} 行为空")
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"第 {line_number} 行不是合法 JSON: {exc}")
                continue
            try:
                entries.append(WordEntry.model_validate(data))
            except ValidationError as exc:
                errors.append(f"第 {line_number} 行 schema 校验失败: {exc}")

    if len(entries) != expect:
        errors.append(f"条目数 {len(entries)}，预期 {expect}")

    words = [entry.word for entry in entries]
    word_set = set(words)
    duplicate_words = sorted(word for word, count in Counter(words).items() if count > 1)
    if duplicate_words:
        errors.append(f"重复单词: {duplicate_words[:10]}")

    en_sentences = [entry.example.en for entry in entries]
    dup_en = sorted(s for s, c in Counter(en_sentences).items() if c > 1)
    if dup_en:
        errors.append(f"重复英文例句 {len(dup_en)} 条")

    zh_sentences = [entry.example.zh for entry in entries]
    dup_zh = sorted(s for s, c in Counter(zh_sentences).items() if c > 1)
    if dup_zh:
        errors.append(f"重复中文例句 {len(dup_zh)} 条")

    # Day schedule integrity: 1..(expect // words_per_day), exactly words_per_day each.
    day_groups: dict[int, list[WordEntry]] = defaultdict(list)
    for entry in entries:
        day_groups[entry.day].append(entry)

    if expect % words_per_day == 0 and len(entries) == expect:
        expected_days = set(range(1, expect // words_per_day + 1))
        actual_days = set(day_groups.keys())
        if actual_days != expected_days:
            errors.append(
                f"day 覆盖不完整: 预期 1..{len(expected_days)}，实际共 {len(actual_days)} 天"
            )
        bad_day_sizes = [
            (day, len(group))
            for day, group in sorted(day_groups.items())
            if len(group) != words_per_day
        ]
        if bad_day_sizes:
            errors.append(f"部分天数词数不是 {words_per_day}: {bad_day_sizes[:10]}")

    # Check same-day lemma collisions.
    lemma_collisions = 0
    for day, group in sorted(day_groups.items()):
        roots: set[str] = set()
        for entry in group:
            root = entry.lemma if (entry.lemma and entry.lemma in word_set) else entry.word
            if root in roots:
                lemma_collisions += 1
                errors.append(f"day {day} 存在同词根冲突: {entry.word} (root={root})")
            roots.add(root)

    excluded = STOPWORDS | SENSITIVE_WORDS | EXTRA_EXCLUDED_WORDS
    for entry in entries:
        if not is_valid_ipa(entry.phonetic):
            errors.append(f"{entry.word}: 音标包含非标准 IPA 字符 ({entry.phonetic})")
        if entry.word in excluded:
            errors.append(f"{entry.word}: 禁用/低价值词不应出现在数据集中")
        if entry.lemma is not None and entry.lemma not in word_set:
            errors.append(f"{entry.word}: lemma '{entry.lemma}' 不在最终词库中")

        allowed = _allowed_tokens(entry)
        en_tokens = set(TOKEN_RE.findall(entry.example.en.lower()))
        if not (en_tokens & allowed):
            errors.append(f"{entry.word}: 例句未包含目标词或其变形")
        if not CJK_RE.search(entry.example.zh):
            errors.append(f"{entry.word}: 例句中文翻译缺少中文")

        for col in entry.collocations:
            col_tokens = set(TOKEN_RE.findall(col.en.lower()))
            if not (col_tokens & allowed):
                errors.append(f"{entry.word}: 搭配 '{col.en}' 未包含目标词或其变形")
            if not CJK_RE.search(col.zh):
                errors.append(f"{entry.word}: 搭配 '{col.en}' 中文释义缺少中文")

    tag_counts = Counter(tag for entry in entries for tag in entry.tags)
    if expect >= 8000:
        for tag, minimum in MIN_TAG_COUNTS.items():
            if tag_counts[tag] < minimum:
                warnings.append(f"tag {tag} 仅 {tag_counts[tag]} 条，低于建议值 {minimum}")

    the_starters = sum(1 for entry in entries if entry.example.en.startswith("The "))
    the_ratio = round(the_starters / len(entries), 4) if entries else 0.0
    if entries and the_ratio > 0.25:
        warnings.append(f"以 'The ' 开头的例句占比偏高: {the_ratio:.1%}")

    level_counts = Counter(entry.level for entry in entries)
    topic_counts = Counter(entry.topic for entry in entries)
    stats: dict[str, object] = {
        "total": len(entries),
        "unique_words": len(word_set),
        "unique_en": len(set(en_sentences)),
        "unique_zh": len(set(zh_sentences)),
        "total_days": len(day_groups),
        "level_counts": {str(lvl): level_counts.get(lvl, 0) for lvl in range(1, 6)},
        "topic_counts": dict(sorted(topic_counts.items())),
        "tag_counts": dict(sorted(tag_counts.items())),
        "senses_per_word": round(sum(len(e.senses) for e in entries) / len(entries), 2)
        if entries
        else 0,
        "collocations_per_word": round(sum(len(e.collocations) for e in entries) / len(entries), 2)
        if entries
        else 0,
        "the_starter_ratio": the_ratio,
        "lemma_collisions": lemma_collisions,
    }
    return ValidationReport(ok=not errors, errors=errors, warnings=warnings, stats=stats)
