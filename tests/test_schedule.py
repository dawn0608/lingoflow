from __future__ import annotations

import pytest

from lingoflow.schedule import SchedulableItem, schedule_days


def _make_items() -> list[SchedulableItem]:
    items: list[SchedulableItem] = []
    # 32 words = 4 days: 2 topics (work, travel) + general action/description words + a lemma pair
    work_words = [
        ("deadline", "project", "n."),
        ("manager", "project", "n."),
        ("schedule", "project", "v."),
        ("meeting", "office", "n."),
        ("colleague", "office", "n."),
        ("promote", "career", "v."),
        ("salary", "career", "n."),
        ("intern", "career", "n."),
        ("resume", "career", "n."),
        ("interview", "career", "n."),
        ("budget", "project", "n."),
        ("feedback", "office", "n."),
    ]
    for i, (w, scene, pos) in enumerate(work_words):
        items.append(
            SchedulableItem(w, level=1, rank=100 + i, topic="work", scene=scene, primary_pos=pos)
        )

    travel_words = [
        ("airport", "flight", "n."),
        ("boarding", "flight", "n."),
        ("passport", "flight", "n."),
        ("luggage", "flight", "n."),
        ("hotel", "stay", "n."),
        ("resort", "stay", "n."),
        ("itinerary", "trip", "n."),
        ("souvenir", "trip", "n."),
        ("customs", "flight", "n."),
        ("terminal", "flight", "n."),
        ("depart", "flight", "v."),
        ("departed", "flight", "adj."),  # lemma collision candidate with depart
    ]
    for i, (w, scene, pos) in enumerate(travel_words):
        lemma = "depart" if w == "departed" else None
        items.append(
            SchedulableItem(
                w, level=1, rank=200 + i, topic="travel", scene=scene, primary_pos=pos, lemma=lemma
            )
        )

    general_words = [
        ("adapt", "action", "v."),
        ("achieve", "action", "v."),
        ("improve", "action", "v."),
        ("confirm", "action", "v."),
        ("flexible", "description", "adj."),
        ("reliable", "description", "adj."),
        ("urgent", "description", "adj."),
        ("smooth", "description", "adj."),
    ]
    for i, (w, topic, pos) in enumerate(general_words):
        items.append(
            SchedulableItem(w, level=1, rank=300 + i, topic=topic, scene=topic, primary_pos=pos)
        )
    return items


def test_schedule_days_produces_exact_groups_without_collisions() -> None:
    items = _make_items()
    result = schedule_days(items, words_per_day=8, window_days=10)
    assert len(result.day_by_word) == 32
    assert set(result.day_by_word.values()) == {1, 2, 3, 4}
    assert result.day_by_word["depart"] != result.day_by_word["departed"]
    assert result.stats["same_family_collisions"] == 0
    assert result.stats["mixed_unrelated_days"] == 0


def test_schedule_days_rejects_non_multiple_of_eight() -> None:
    items = _make_items()[:7]
    with pytest.raises(ValueError):
        schedule_days(items, words_per_day=8)
