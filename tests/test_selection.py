from __future__ import annotations

from lingoflow.ecdict import EcdictRecord, parse_tags
from lingoflow.selection import (
    Candidate,
    assign_progressive_levels,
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
    collins: int = 4,
    oxford: int = 1,
    exchange: str = "",
) -> EcdictRecord:
    return EcdictRecord(
        word=word,
        phonetic_raw=phonetic,
        translation=translation,
        tags=parse_tags(tags),
        bnc=freq,
        frq=0,
        collins=collins,
        oxford=oxford,
        exchange_raw=exchange,
    )


def build_pool() -> dict[str, Candidate]:
    records: list[EcdictRecord] = []
    travel_words: set[str] = set()
    ipa_map: dict[str, str] = {}
    for index in range(40):
        word = f"{chr(97 + index % 26)}{chr(97 + (index // 26) % 26)}x"
        ipa_map[word] = "/tɛst/"
        if index < 10:
            records.append(make_record(word, "cet4", freq=500 + index, collins=5, oxford=1))
        elif index < 18:
            records.append(make_record(word, "cet4", freq=3800 + index, collins=3, oxford=0))
        elif index < 26:
            records.append(make_record(word, "cet6", freq=7000 + index, collins=2, oxford=0))
        elif index < 34:
            records.append(
                make_record(word, "ielts toefl", freq=11000 + index, collins=1, oxford=0)
            )
        else:
            travel_words.add(word)
            records.append(make_record(word, "", freq=14000 + index, collins=0, oxford=0))

    records.extend(
        [
            make_record("the", "cet4"),
            make_record("ab", "cet4"),
            make_record("nophonetic", "cet4", phonetic="", collins=2, oxford=0),
            make_record("nocjk", "cet4", translation="n. test", collins=2, oxford=0),
            make_record("behaviour", "cet4", freq=900, collins=4, oxford=1),
            make_record("behavior", "toefl", freq=800, collins=4, oxford=1),
            make_record("protend", "cet6", freq=0, collins=0, oxford=0),
        ]
    )
    ipa_map["behaviour"] = "/bɪˈheɪvjɚ/"
    ipa_map["behavior"] = "/bɪˈheɪvjɚ/"
    return build_candidates(records, ipa_map, travel_words)


def test_build_candidates_filters_and_deduplicates_spellings() -> None:
    candidates = build_pool()
    assert "the" not in candidates
    assert "ab" not in candidates
    assert "nophonetic" not in candidates
    assert "nocjk" not in candidates
    assert "protend" not in candidates
    # British variant merged into US mainstream spelling with combined tags.
    assert "behaviour" not in candidates
    assert "behavior" in candidates
    assert {"cet4", "toefl", "oxford"}.issubset(candidates["behavior"].tags)


def test_assign_progressive_levels_orders_easier_before_harder() -> None:
    pool = build_pool()
    cands = list(pool.values())
    assign_progressive_levels(cands)
    easy = next(c for c in cands if "cet4" in c.tags and c.collins == 5)
    hard = next(c for c in cands if "ielts" in c.tags and c.collins == 1)
    assert easy.level <= hard.level


def test_select_candidates_and_round_trip(tmp_path) -> None:
    candidates = build_pool()
    selected, reserve, stats = select_candidates(candidates, target=32, reserve_size=5)
    assert len(selected) == 32
    assert len(reserve) == 5
    assert len({candidate.word for candidate in selected}) == 32
    assert stats["shortfall"] == 0

    path = tmp_path / "selected.jsonl"
    write_candidates(path, selected)
    loaded = read_candidates(path)
    assert [candidate.word for candidate in loaded] == [candidate.word for candidate in selected]
    assert loaded[0].level == selected[0].level


def test_load_travel_words(tmp_path) -> None:
    path = tmp_path / "travel.txt"
    path.write_text("# comment\n\npassport\nPASSPORT\nbad word\nitinerary\n", encoding="utf-8")
    assert load_travel_words(path) == {"passport", "itinerary"}
