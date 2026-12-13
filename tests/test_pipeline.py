from __future__ import annotations

from lingoflow.llm import EnrichedWord
from lingoflow.pipeline import build_dataset
from lingoflow.schema import Collocation, Example, Sense, Topic
from lingoflow.selection import Candidate
from lingoflow.senses import Sense as RefSense


def make_candidate(word: str, *, rank: int = 100, lemma: str | None = None) -> Candidate:
    return Candidate(
        word=word,
        phonetic="/tɛst/",
        senses=(RefSense(pos="n.", cn=("测试",)),),
        tags=frozenset({"cet4"}),
        raw_tags=frozenset({"cet4"}),
        rank=rank,
        level=1,
        collins=4,
        oxford=1,
        forms=frozenset({f"{word}s"}),
        lemma=lemma,
    )


def make_enriched(
    word: str,
    *,
    topic: Topic = "daily",
    en: str | None = None,
    zh: str | None = None,
) -> EnrichedWord:
    return EnrichedWord(
        word=word,
        phonetic="/tɛst/",
        senses=(Sense(pos="n.", cn=["测试"]),),
        collocations=(
            Collocation(en=f"fresh {word}", zh="新鲜词"),
            Collocation(en=f"buy {word}", zh="购买词"),
        ),
        example=Example(
            en=en or f"We bought a fresh {word} from the neighborhood market today.",
            zh=zh or f"我们今天在附近市场买了一个新鲜的{word}。",
        ),
        topic=topic,
        scene="shopping",
    )


def test_build_uses_reserve_and_assigns_days() -> None:
    base_words = ["apple", "bread", "coffee", "dinner", "fruit", "lunch", "salad", "sugar"]
    selected = [make_candidate(w, rank=100 + i) for i, w in enumerate(base_words)]
    reserve = [make_candidate("tomato", rank=200)]

    enriched = {w: make_enriched(w) for w in base_words[:-1]}
    enriched["tomato"] = make_enriched("tomato")

    result = build_dataset(selected, reserve, enriched, expect=8, words_per_day=8)
    assert len(result.entries) == 8
    assert result.stats["reserve_used"] == 1
    assert {entry.day for entry in result.entries} == {1}
    assert "tomato" in {entry.word for entry in result.entries}


def test_build_skips_duplicate_zh_and_filters_dangling_lemma() -> None:
    words = ["apple", "bread", "coffee", "dinner", "fruit", "lunch", "salad", "sugar"]
    selected = [make_candidate(w, rank=100 + i) for i, w in enumerate(words)]
    selected[0].lemma = "nonexistent"
    reserve = [make_candidate("tomato", rank=200)]

    enriched = {w: make_enriched(w) for w in words}
    # Force duplicate zh translation on "sugar" so reserve "tomato" replaces it.
    enriched["sugar"] = make_enriched("sugar", zh=enriched["apple"].example.zh)
    enriched["tomato"] = make_enriched("tomato")

    result = build_dataset(selected, reserve, enriched, expect=8, words_per_day=8)
    words_out = {entry.word for entry in result.entries}
    assert "tomato" in words_out
    assert "sugar" not in words_out
    apple = next(e for e in result.entries if e.word == "apple")
    assert apple.lemma is None
