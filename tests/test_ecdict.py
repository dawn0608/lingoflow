from __future__ import annotations

import csv

from lingoflow.ecdict import iter_records, parse_exchange, parse_tags, simple_forms

HEADER = [
    "word",
    "phonetic",
    "definition",
    "translation",
    "pos",
    "collins",
    "oxford",
    "tag",
    "bnc",
    "frq",
    "exchange",
    "detail",
    "audio",
]


def test_parse_tags_and_exchange() -> None:
    assert parse_tags("cet4 cet6 ielts") == frozenset({"cet4", "cet6", "ielts"})
    info = parse_exchange("0:abandon/1:dp/p:abandoned/i:abandoning/3:abandons", word="abandoned")
    assert info.lemma == "abandon"
    assert info.inflection_codes == "dp"
    assert info.forms == frozenset({"abandoning", "abandons"})


def test_simple_forms_excludes_base_word() -> None:
    forms = simple_forms("study")
    assert "studies" in forms
    assert "studied" in forms
    assert "study" not in forms


def test_iter_records_handles_quoted_newlines(tmp_path) -> None:
    path = tmp_path / "ecdict.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerow(
            [
                "apple",
                "ˈæpl",
                "fruit",
                "n. 苹果\n[计] 苹果",
                "",
                "5",
                "1",
                "cet4 ielts",
                "100",
                "200",
                "s:apples",
                "",
                "",
            ]
        )

    records = list(iter_records(path))
    assert len(records) == 1
    record = records[0]
    assert record.word == "apple"
    assert record.phonetic_raw == "ˈæpl"
    assert "苹果" in record.translation
    assert record.tags == frozenset({"cet4", "ielts"})
    assert record.freq_rank == 100
    assert record.collins == 5
