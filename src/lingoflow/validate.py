"""Validate the final JSONL dataset."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from .config import (
    CJK_RE,
    MIN_TAG_COUNTS,
    SENSITIVE_WORDS,
    STOPWORDS,
    TOKEN_RE,
)
from .schema import WordEntry
from .selection import read_candidates
from .tatoeba import simple_forms


@dataclass(slots=True)
class ValidationReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    stats: dict[str, object]


def load_forms_map(paths: list[Path]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for path in paths:
        if not path.exists():
            continue
        for candidate in read_candidates(path):
            forms = set(candidate.forms)
            if len(forms) <= 1:
                forms |= simple_forms(candidate.word)
            forms.add(candidate.word)
            mapping[candidate.word] = forms
    return mapping


def validate_dataset(
    path: Path,
    *,
    expect: int = 8000,
    forms_paths: list[Path] | None = None,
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

    forms_map = load_forms_map(forms_paths or [])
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
    duplicate_words = sorted(word for word, count in Counter(words).items() if count > 1)
    if duplicate_words:
        errors.append(f"重复单词: {duplicate_words[:10]}")

    sentences = [entry.example.en for entry in entries]
    duplicate_sentences = sorted(
        sentence for sentence, count in Counter(sentences).items() if count > 1
    )
    if duplicate_sentences:
        errors.append(f"重复例句 {len(duplicate_sentences)} 条")

    for entry in entries:
        forms = forms_map.get(entry.word, simple_forms(entry.word))
        tokens = set(TOKEN_RE.findall(entry.example.en.lower()))
        if not tokens & forms:
            errors.append(f"{entry.word}: 例句未包含目标词或其变形")
        if not CJK_RE.search(entry.example.zh):
            errors.append(f"{entry.word}: 中文翻译缺少中文")
        if entry.word in STOPWORDS:
            errors.append(f"{entry.word}: 功能词不应出现在数据集中")
        if entry.word in SENSITIVE_WORDS:
            errors.append(f"{entry.word}: 敏感词不应出现在数据集中")
        if entry.example.source == "tatoeba" and not entry.example.source_id:
            errors.append(f"{entry.word}: Tatoeba 例句缺少 source_id")

    tag_counts = Counter(tag for entry in entries for tag in entry.tags)
    for tag, minimum in MIN_TAG_COUNTS.items():
        if tag_counts[tag] < minimum:
            warnings.append(f"tag {tag} 仅 {tag_counts[tag]} 条，低于建议值 {minimum}")

    stats: dict[str, object] = {
        "total": len(entries),
        "unique_words": len(set(words)),
        "unique_sentences": len(set(sentences)),
        "tag_counts": dict(sorted(tag_counts.items())),
        "source_counts": dict(sorted(Counter(entry.example.source for entry in entries).items())),
        "senses_per_word": round(sum(len(entry.senses) for entry in entries) / len(entries), 2)
        if entries
        else 0,
    }
    return ValidationReport(ok=not errors, errors=errors, warnings=warnings, stats=stats)
