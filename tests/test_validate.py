from __future__ import annotations

import json
from pathlib import Path

from lingoflow.validate import validate_dataset


def make_entry(
    word: str,
    *,
    day: int = 1,
    phonetic: str = "/tɛst/",
    en: str | None = None,
    zh: str | None = None,
    lemma: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "word": word,
        "phonetic": phonetic,
        "level": 1,
        "rank": 100,
        "day": day,
        "topic": "daily",
        "forms": [f"{word}s"],
        "senses": [{"pos": "n.", "cn": ["测试"]}],
        "collocations": [
            {"en": f"fresh {word}", "zh": "新鲜的"},
            {"en": f"buy {word}", "zh": "购买"},
        ],
        "example": {
            "en": en or f"We bought a fresh {word} at the local market yesterday.",
            "zh": zh or f"我们昨天在当地市场买了一个新鲜的{word}。",
        },
        "tags": ["cet4"],
    }
    if lemma is not None:
        payload["lemma"] = lemma
    return payload


def write_entries(path: Path, entries: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def test_valid_file_passes(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    words = ["avocado", "bread", "coffee", "dinner", "fruit", "lunch", "salad", "sugar"]
    write_entries(path, [make_entry(w, day=1) for w in words])
    report = validate_dataset(path, expect=8, words_per_day=8)
    assert report.ok, report.errors
    assert report.stats["total"] == 8
    assert report.stats["total_days"] == 1


def test_invalid_ipa_is_an_error(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(path, [make_entry("aerial", phonetic="/ˈєəriəl/")])
    report = validate_dataset(path, expect=1, words_per_day=1)
    assert not report.ok
    assert any("schema" in error or "音标" in error for error in report.errors)


def test_duplicate_zh_is_an_error(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(
        path,
        [
            make_entry("avocado", zh="完全相同的中文翻译。"),
            make_entry("bread", zh="完全相同的中文翻译。"),
        ],
    )
    report = validate_dataset(path, expect=2, words_per_day=2)
    assert not report.ok
    assert any("重复中文例句" in error for error in report.errors)


def test_same_day_lemma_collision_is_an_error(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(
        path,
        [
            make_entry("abandon", day=1),
            make_entry("abandoned", day=1, lemma="abandon"),
        ],
    )
    report = validate_dataset(path, expect=2, words_per_day=2)
    assert not report.ok
    assert any("同词根冲突" in error for error in report.errors)
