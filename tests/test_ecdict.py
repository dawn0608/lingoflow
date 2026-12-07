from __future__ import annotations

import csv

from lingoflow.ecdict import (
    iter_records,
    normalize_phonetic,
    parse_exchange,
    parse_tags,
)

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


def test_normalize_phonetic() -> None:
    assert normalize_phonetic("ə'bændən") == "/əˈbændən/"
    assert normalize_phonetic("[hʊd]") == "/hʊd/"
    assert normalize_phonetic("hʊd; hʊd") == "/hʊd/"
    assert normalize_phonetic("әˈbæk") == "/əˈbæk/"
    assert normalize_phonetic(".entəˈtein") == "/ˌentəˈtein/"
    assert normalize_phonetic("pə:l") == "/pəːl/"
    assert normalize_phonetic("") is None
    assert normalize_phonetic("苹果") is None


def test_parse_tags_and_exchange() -> None:
    assert parse_tags("cet4 cet6 ielts") == frozenset({"cet4", "cet6", "ielts"})
    assert parse_exchange("p:abandoned/i:abandoning/3:abandons/d:abandoned") == {
        "abandoned",
        "abandoning",
        "abandons",
    }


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
