from __future__ import annotations

from lingoflow.ecdict import EcdictRecord, parse_tags
from lingoflow.selection import (
    Candidate,
    build_candidates,
    load_travel_words,
    read_candidates,
    select_candidates,
    write_candidates,
)


def make_record(
    word: str,
    tags: str,
    *,
    translation: str = "n. 测试",
    phonetic: str = "test",
    freq: int = 100,
    exchange: str = "",
) -> EcdictRecord:
    return EcdictRecord(
        word=word,
        phonetic_raw=phonetic,
        translation=translation,
        tags=parse_tags(tags),
        bnc=freq,
        frq=0,
        collins=5,
        oxford=1,
        exchange_raw=exchange,
    )


def build_pool() -> dict[str, Candidate]:
    records: list[EcdictRecord] = []
    travel_words: set[str] = set()
    for index in range(40):
        word = f"{chr(97 + index % 26)}{chr(97 + (index // 26) % 26)}x"
        if index < 12:
            tags = "cet4"
        elif index < 20:
            tags = "cet6"
        elif index < 24:
            tags = "ielts"
        elif index < 28:
            tags = "toefl"
        elif index < 32:
            tags = ""
            travel_words.add(word)
        else:
            tags = ""
        records.append(make_record(word, tags, freq=100 + index))
    records.extend(
        [
            make_record("the", "cet4"),
            make_record("ab", "cet4"),
            make_record("nophonetic", "cet4", phonetic=""),
            make_record("nocjk", "cet4", translation="n. test"),
        ]
    )
    return build_candidates(records, travel_words)


def test_build_candidates_filters_invalid_entries() -> None:
    candidates = build_pool()
    assert len(candidates) == 40
    assert "the" not in candidates
    assert "ab" not in candidates
    assert "nophonetic" not in candidates
    assert "nocjk" not in candidates


def test_build_candidates_prefers_richer_duplicate() -> None:
    candidates = build_candidates(
        [
            make_record("alpha", ""),
            make_record("alpha", "cet4 cet6"),
        ],
        set(),
    )
    assert candidates["alpha"].tags == frozenset({"cet4", "cet6"})


def test_select_candidates_and_round_trip(tmp_path) -> None:
    candidates = build_pool()
    selected, reserve, stats = select_candidates(
        candidates, target=30, reserve_size=5, travel_cap=4
    )
    assert len(selected) == 30
    assert len(reserve) == 5
    assert len({candidate.word for candidate in selected}) == 30
    tag_counts = stats["tag_counts"]
    assert isinstance(tag_counts, dict)
    for tag in ("cet4", "cet6", "ielts", "toefl", "travel"):
        assert tag_counts.get(tag, 0) > 0

    path = tmp_path / "selected.jsonl"
    write_candidates(path, selected)
    loaded = read_candidates(path)
    assert [candidate.word for candidate in loaded] == [candidate.word for candidate in selected]
    assert loaded[0].senses[0].cn == ("测试",)


def test_load_travel_words(tmp_path) -> None:
    path = tmp_path / "travel.txt"
    path.write_text("# comment\n\npassport\nPASSPORT\nbad word\nitinerary\n", encoding="utf-8")
    assert load_travel_words(path) == {"passport", "itinerary"}
