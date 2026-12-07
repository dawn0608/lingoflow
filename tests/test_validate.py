from __future__ import annotations

import json
from pathlib import Path

from lingoflow.validate import validate_dataset


def make_entry(
    word: str,
    *,
    source: str = "deepseek",
    source_id: str | None = None,
    en: str | None = None,
) -> dict[str, object]:
    example: dict[str, object] = {
        "en": en or f"I bought a fresh {word} at the market.",
        "zh": "我在市场买了一份新鲜的。",
        "source": source,
    }
    if source_id is not None:
        example["source_id"] = source_id
    return {
        "word": word,
        "phonetic": "/test/",
        "senses": [{"pos": "n.", "cn": ["测试"]}],
        "example": example,
        "tags": ["cet4"],
    }


def write_entries(path: Path, entries: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def test_valid_file(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(path, [make_entry("apple"), make_entry("banana")])
    report = validate_dataset(path, expect=2)
    assert report.ok, report.errors
    assert report.stats["total"] == 2
    assert report.stats["source_counts"] == {"deepseek": 2}


def test_duplicate_word_is_an_error(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(path, [make_entry("apple"), make_entry("apple")])
    report = validate_dataset(path, expect=2)
    assert not report.ok
    assert any("重复单词" in error for error in report.errors)


def test_example_without_target_word_is_an_error(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(
        path,
        [make_entry("apple", en="I bought fresh fruit at the market.")],
    )
    report = validate_dataset(path, expect=1)
    assert not report.ok
    assert any("例句未包含目标词" in error for error in report.errors)


def test_tatoeba_requires_source_id(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(path, [make_entry("apple", source="tatoeba")])
    report = validate_dataset(path, expect=1)
    assert not report.ok
    assert any("schema" in error for error in report.errors)


def test_expect_mismatch_is_an_error(tmp_path) -> None:
    path = tmp_path / "words.jsonl"
    write_entries(path, [make_entry("apple")])
    report = validate_dataset(path, expect=2)
    assert not report.ok
    assert any("条目数" in error for error in report.errors)
