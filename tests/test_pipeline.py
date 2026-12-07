from __future__ import annotations

from lingoflow.pipeline import build_dataset, example_contains_word, make_entry
from lingoflow.schema import Example, Source
from lingoflow.selection import Candidate
from lingoflow.senses import Sense


def make_candidate(word: str) -> Candidate:
    return Candidate(
        word=word,
        phonetic="/test/",
        senses=(Sense(pos="n.", cn=("测试",)),),
        tags=frozenset({"cet4"}),
        freq_rank=100,
        collins=5,
        oxford=1,
        forms=frozenset({word}),
    )


def make_example(en: str, *, source: Source = "deepseek", source_id: str | None = None) -> Example:
    return Example(en=en, zh="这是一个中文翻译。", source=source, source_id=source_id)


def test_build_uses_reserve_to_fill_gaps() -> None:
    selected = [make_candidate("apple")]
    reserve = [make_candidate("banana")]
    examples = {
        "apple": make_example("I bought a fresh apple at the market."),
        "banana": make_example("She bought a yellow banana at the market."),
    }
    result = build_dataset(selected, reserve, {}, examples, expect=2)
    assert [entry.word for entry in result.entries] == ["apple", "banana"]
    assert result.stats["reserve_used"] == 1


def test_build_skips_duplicate_sentences() -> None:
    selected = [make_candidate("apple"), make_candidate("banana")]
    reserve = [make_candidate("cherry")]
    shared = make_example("I ate an apple and a banana after lunch.")
    examples = {
        "apple": shared,
        "banana": shared,
        "cherry": make_example("I picked a ripe cherry from the tree."),
    }
    result = build_dataset(selected, reserve, {}, examples, expect=2)
    assert [entry.word for entry in result.entries] == ["apple", "cherry"]
    assert result.stats["skipped_duplicate"] == 1


def test_example_contains_inflected_form() -> None:
    candidate = make_candidate("abandon")
    candidate.forms = frozenset({"abandon", "abandoned"})
    example = make_example("They abandoned the old house years ago.")
    assert example_contains_word(candidate, example)


def test_make_entry_drops_english_laced_definitions() -> None:
    candidate = make_candidate("rose")
    candidate.senses = (
        Sense(pos="n.", cn=("玫瑰",)),
        Sense(pos="vt.", cn=("使成玫瑰色 rise的过去式",)),
    )
    entry = make_entry(candidate, make_example("I gave her a red rose."))
    assert len(entry.senses) == 1
    assert entry.senses[0].cn == ["玫瑰"]


def test_build_prefers_deepseek_by_default() -> None:
    candidate = make_candidate("apple")
    tatoeba = {
        "apple": make_example(
            "I ate a red apple after lunch.",
            source="tatoeba",
            source_id="eng:1/cmn:2",
        )
    }
    generated = {"apple": make_example("She bought a green apple at the market.")}
    default_result = build_dataset([candidate], [], tatoeba, generated, expect=1)
    assert default_result.entries[0].example.source == "deepseek"

    tatoeba_result = build_dataset(
        [candidate],
        [],
        tatoeba,
        generated,
        expect=1,
        prefer_tatoeba=True,
    )
    assert tatoeba_result.entries[0].example.source == "tatoeba"
