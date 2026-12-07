from __future__ import annotations

import bz2

from lingoflow.schema import Example
from lingoflow.selection import Candidate
from lingoflow.senses import Sense
from lingoflow.tatoeba import (
    is_valid_chinese,
    is_valid_english,
    load_links,
    match_examples,
    read_examples,
    scan_english_sentences,
    simple_forms,
    write_examples,
)


def make_candidate(word: str, forms: set[str] | None = None) -> Candidate:
    return Candidate(
        word=word,
        phonetic="/test/",
        senses=(Sense(pos="n.", cn=("测试",)),),
        tags=frozenset({"cet4"}),
        freq_rank=100,
        collins=5,
        oxford=1,
        forms=frozenset({word, *(forms or set())}),
    )


def test_sentence_filters_and_forms() -> None:
    assert is_valid_english("I ate a red apple after lunch.")
    assert not is_valid_english("I ate a red apple after lunch")
    assert not is_valid_english("apple")
    assert is_valid_chinese("午饭后我吃了一个红苹果。")
    assert not is_valid_chinese("apple")
    forms = simple_forms("study")
    assert {"studies", "studied", "studying"} <= forms


def test_load_links_handles_both_column_orders(tmp_path) -> None:
    path = tmp_path / "links.tsv.bz2"
    path.write_bytes(bz2.compress(b"10\t20\n30\t10\n"))
    links = load_links({10: "中文"}, path)
    assert links[20] == [10]
    assert links[30] == [10]


def test_scan_english_sentences(tmp_path) -> None:
    path = tmp_path / "eng.tsv.bz2"
    path.write_bytes(bz2.compress(b"1\teng\tI ate a red apple after lunch.\n2\teng\tToo short.\n"))
    matched = scan_english_sentences({"apple": {"apple"}}, path)
    assert 1 in matched
    assert matched[1][0].startswith("I ate")


def test_match_examples_and_round_trip(tmp_path) -> None:
    candidates = [make_candidate("apple", {"apples"}), make_candidate("banana")]
    matched = {
        1: ("I ate a red apple after lunch.", {"apple"}),
        2: ("She bought a yellow banana at the market.", {"banana"}),
    }
    links = {1: [10], 2: [20]}
    cmn = {
        10: "午饭后我吃了一个红苹果。",
        20: "她在市场买了一根黄香蕉。",
    }
    examples, stats = match_examples(candidates, matched, links, cmn)
    assert examples["apple"].source == "tatoeba"
    assert examples["apple"].source_id == "eng:1/cmn:10"
    assert examples["banana"].source_id == "eng:2/cmn:20"
    assert stats["coverage"] == 1.0

    path = tmp_path / "examples.jsonl"
    write_examples(path, examples)
    loaded = read_examples(path)
    assert loaded["apple"] == examples["apple"]


def test_sentence_is_not_reused_across_words() -> None:
    candidates = [make_candidate("apple"), make_candidate("apple2", {"apple"})]
    matched = {1: ("I ate a red apple after lunch.", {"apple"})}
    links = {1: [10]}
    cmn = {10: "午饭后我吃了一个红苹果。"}
    examples, _ = match_examples(candidates, matched, links, cmn)
    assert len(examples) == 1


def test_example_model_rejects_missing_source_id() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Example(en="I ate a red apple.", zh="我吃了一个苹果。", source="tatoeba")
