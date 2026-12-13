"""1,000-day x 8-word thematic clustering and difficulty-progressive scheduler."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .config import COMPATIBLE_TOPIC_PAIRS, GENERAL_TOPICS, WORDS_PER_DAY


@dataclass(frozen=True, slots=True)
class SchedulableItem:
    """Minimal scheduling view of a word prior to assigning its final ``day``."""

    word: str
    level: int
    rank: int
    topic: str
    scene: str
    primary_pos: str
    lemma: str | None = None


@dataclass(slots=True)
class ScheduleResult:
    day_by_word: dict[str, int]
    stats: dict[str, object]


def _family_root(item: SchedulableItem, all_words: set[str]) -> str:
    if item.lemma and item.lemma in all_words:
        return item.lemma
    return item.word


def _stem_conflict(word_a: str, word_b: str) -> bool:
    """Detect closely related morphological pairs to avoid same-day collisions."""

    if word_a == word_b:
        return True
    shorter, longer = (word_a, word_b) if len(word_a) <= len(word_b) else (word_b, word_a)
    if len(shorter) >= 5 and longer.startswith(shorter):
        return True
    prefix = 0
    for ca, cb in zip(word_a, word_b, strict=False):
        if ca == cb:
            prefix += 1
        else:
            break
    return prefix >= 6 and min(len(word_a), len(word_b)) - prefix <= 3


def _conflicts_with_group(
    candidate: SchedulableItem,
    group: Sequence[SchedulableItem],
    roots: dict[str, str],
) -> bool:
    cand_root = roots[candidate.word]
    for existing in group:
        if roots[existing.word] == cand_root or _stem_conflict(candidate.word, existing.word):
            return True
    return False


def _pick_from_pool(
    pool: list[SchedulableItem],
    count: int,
    group: list[SchedulableItem],
    roots: dict[str, str],
    *,
    prefer_scene: str | None = None,
) -> list[SchedulableItem]:
    """Pop up to *count* items favoring scene cohesion, POS balance, and no family clash."""

    picked: list[SchedulableItem] = []
    while len(picked) < count and pool:
        existing_pos = Counter(item.primary_pos for item in group)
        best_idx: int | None = None
        best_score: tuple[int, int, int, int, int] | None = None

        for idx, item in enumerate(pool):
            clash = 1 if _conflicts_with_group(item, group, roots) else 0
            scene_miss = 0 if (prefer_scene and item.scene == prefer_scene) else 1
            pos_load = existing_pos[item.primary_pos]
            score = (clash, scene_miss, pos_load, item.level, idx)
            if best_score is None or score < best_score:
                best_score = score
                best_idx = idx
                if clash == 0 and scene_miss == 0 and pos_load == 0:
                    break

        assert best_idx is not None
        chosen = pool.pop(best_idx)
        picked.append(chosen)
        group.append(chosen)
        if prefer_scene is None:
            prefer_scene = chosen.scene
    return picked


def _select_partner_topic(
    primary: str,
    concrete_pools: dict[str, list[SchedulableItem]],
) -> str | None:
    """Pick the most semantically compatible concrete topic that still has available words."""

    for partner in COMPATIBLE_TOPIC_PAIRS.get(primary, ()):
        if concrete_pools.get(partner):
            return partner
    candidates = [
        (len(items), topic) for topic, items in concrete_pools.items() if topic != primary and items
    ]
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _group_primary_topic(group: Sequence[SchedulableItem]) -> str:
    concrete = Counter(item.topic for item in group if item.topic not in GENERAL_TOPICS)
    if concrete:
        return concrete.most_common(1)[0][0]
    return Counter(item.topic for item in group).most_common(1)[0][0]


def _resolve_family_collisions(
    groups: list[list[SchedulableItem]],
    roots: dict[str, str],
) -> None:
    """Swap out any same-day morphological collision with a non-conflicting same-topic day."""

    for idx, group in enumerate(groups):
        for pos_i in range(len(group)):
            item = group[pos_i]
            others = group[:pos_i] + group[pos_i + 1 :]
            if not _conflicts_with_group(item, others, roots):
                continue

            swapped = False
            for same_topic_only in (True, False):
                for j, target_group in enumerate(groups):
                    if j == idx:
                        continue
                    if _conflicts_with_group(item, target_group, roots):
                        continue
                    for pos_j, candidate in enumerate(target_group):
                        if same_topic_only and candidate.topic != item.topic:
                            continue
                        if _conflicts_with_group(candidate, others, roots):
                            continue
                        group[pos_i], target_group[pos_j] = candidate, item
                        swapped = True
                        break
                    if swapped:
                        break
                if swapped:
                    break


def _interleave_groups(groups: list[list[SchedulableItem]]) -> list[list[SchedulableItem]]:
    """Interleave themes within a difficulty window so learners get daily topic variety."""

    by_topic: dict[str, list[list[SchedulableItem]]] = defaultdict(list)
    for group in groups:
        by_topic[_group_primary_topic(group)].append(group)
    for topic_groups in by_topic.values():
        topic_groups.sort(key=lambda g: sum(item.rank for item in g) / len(g))

    ordered: list[list[SchedulableItem]] = []
    last_topic: str | None = None
    while any(by_topic.values()):
        candidates = [
            (
                1 if topic == last_topic else 0,
                -len(topic_groups),
                sum(item.rank for item in topic_groups[0]) / len(topic_groups[0]),
                topic,
            )
            for topic, topic_groups in by_topic.items()
            if topic_groups
        ]
        candidates.sort()
        chosen_topic = candidates[0][3]
        ordered.append(by_topic[chosen_topic].pop(0))
        last_topic = chosen_topic
    return ordered


def _schedule_window(
    window: list[SchedulableItem],
    roots: dict[str, str],
    *,
    words_per_day: int = WORDS_PER_DAY,
    is_final_window: bool = False,
) -> tuple[list[list[SchedulableItem]], list[SchedulableItem]]:
    """Pack pure single-topic days first and carry leftovers into the next window."""

    concrete_pools: dict[str, list[SchedulableItem]] = defaultdict(list)
    general_pool: list[SchedulableItem] = []

    for item in window:
        if item.topic in GENERAL_TOPICS:
            general_pool.append(item)
        else:
            concrete_pools[item.topic].append(item)

    # Order each concrete pool by scene cluster size so matching scenes stay adjacent.
    for topic, items in concrete_pools.items():
        scene_counts = Counter(item.scene for item in items)
        items.sort(key=lambda item: (-scene_counts[item.scene], item.scene, item.rank, item.word))
        concrete_pools[topic] = items
    general_pool.sort(key=lambda item: (item.rank, item.primary_pos, item.word))

    groups: list[list[SchedulableItem]] = []

    def est_remaining_days() -> int:
        rem_words = len(general_pool) + sum(len(items) for items in concrete_pools.values())
        return max(1, rem_words // words_per_day)

    def desired_general_quota() -> int:
        concrete_total = sum(len(items) for items in concrete_pools.values())
        if concrete_total == 0:
            return min(words_per_day, len(general_pool))
        ideal = round(len(general_pool) / est_remaining_days())
        return min(len(general_pool), max(0, min(3, ideal)))

    # Phase 1: Pack clean single-concrete-topic (+ optional general) days.
    while True:
        gen_quota = desired_general_quota()
        concrete_needed = words_per_day - gen_quota
        ready = [
            (len(items), topic)
            for topic, items in concrete_pools.items()
            if len(items) >= concrete_needed and concrete_needed > 0
        ]
        if not ready:
            break
        ready.sort(reverse=True)
        primary_topic = ready[0][1]
        group: list[SchedulableItem] = []
        primary_pool = concrete_pools[primary_topic]
        anchor_scene = primary_pool[0].scene if primary_pool else None
        _pick_from_pool(primary_pool, concrete_needed, group, roots, prefer_scene=anchor_scene)
        if gen_quota > 0:
            _pick_from_pool(general_pool, gen_quota, group, roots)
        groups.append(group)

    if not is_final_window:
        leftover: list[SchedulableItem] = list(general_pool)
        for items in concrete_pools.values():
            leftover.extend(items)
        _resolve_family_collisions(groups, roots)
        return _interleave_groups(groups), leftover

    # Final window Phase 2: Pack compatible concrete topic pairs cleanly.
    while True:
        rem_total = len(general_pool) + sum(len(items) for items in concrete_pools.values())
        if rem_total < words_per_day:
            break
        gen_quota = desired_general_quota()
        concrete_needed = words_per_day - gen_quota
        concrete_total = sum(len(items) for items in concrete_pools.values())
        if concrete_total < concrete_needed:
            gen_quota = min(len(general_pool), words_per_day - concrete_total)
            concrete_needed = words_per_day - gen_quota

        group = []
        if concrete_needed > 0:
            # Prefer a compatible pair whose combined count >= concrete_needed.
            best_pair: tuple[int, str, str] | None = None
            non_empty = [(len(items), t) for t, items in concrete_pools.items() if items]
            non_empty.sort(reverse=True)
            for cnt_a, topic_a in non_empty:
                for topic_b in COMPATIBLE_TOPIC_PAIRS.get(topic_a, ()):
                    cnt_b = len(concrete_pools.get(topic_b, ()))
                    if cnt_b > 0 and cnt_a + cnt_b >= concrete_needed:
                        score = (cnt_a + cnt_b, topic_a, topic_b)
                        if best_pair is None or score > best_pair:
                            best_pair = score
            if best_pair is not None:
                _, topic_a, topic_b = best_pair
                _pick_from_pool(concrete_pools[topic_a], concrete_needed, group, roots)
                if len(group) < concrete_needed:
                    _pick_from_pool(
                        concrete_pools[topic_b], concrete_needed - len(group), group, roots
                    )
            else:
                primary_topic = non_empty[0][1]
                _pick_from_pool(concrete_pools[primary_topic], concrete_needed, group, roots)
                while len(group) < concrete_needed:
                    partner = _select_partner_topic(primary_topic, concrete_pools)
                    if partner is None:
                        break
                    _pick_from_pool(
                        concrete_pools[partner], concrete_needed - len(group), group, roots
                    )

        if len(group) < words_per_day and general_pool:
            _pick_from_pool(general_pool, words_per_day - len(group), group, roots)
        while len(group) < words_per_day:
            non_empty = [(len(items), t) for t, items in concrete_pools.items() if items]
            if not non_empty:
                break
            non_empty.sort(reverse=True)
            _pick_from_pool(
                concrete_pools[non_empty[0][1]], words_per_day - len(group), group, roots
            )
        groups.append(group)

    _resolve_family_collisions(groups, roots)
    return _interleave_groups(groups), []


def schedule_days(
    items: Sequence[SchedulableItem],
    *,
    words_per_day: int = WORDS_PER_DAY,
    window_days: int = 100,
) -> ScheduleResult:
    """Assign each word a progressive ``day`` (1..N/8) with thematic cohesion and balanced POS."""

    total = len(items)
    if total == 0 or total % words_per_day != 0:
        raise ValueError(f"词条总数 {total} 必须是每日词数 {words_per_day} 的正整数倍")

    all_words = {item.word for item in items}
    roots = {item.word: _family_root(item, all_words) for item in items}

    ordered = sorted(items, key=lambda item: (item.level, item.rank, item.word))
    window_size = max(words_per_day, window_days * words_per_day)

    all_groups: list[list[SchedulableItem]] = []
    carryover: list[SchedulableItem] = []
    starts = list(range(0, total, window_size))

    for idx, start in enumerate(starts):
        chunk = carryover + ordered[start : start + window_size]
        is_final = idx == len(starts) - 1
        window_groups, carryover = _schedule_window(
            chunk,
            roots,
            words_per_day=words_per_day,
            is_final_window=is_final,
        )
        all_groups.extend(window_groups)

    _resolve_family_collisions(all_groups, roots)

    day_by_word: dict[str, int] = {}
    single_concrete = 0
    compatible_pair = 0
    general_only = 0
    mixed_unrelated = 0
    collisions = 0
    distinct_pos_sum = 0

    for day_num, group in enumerate(all_groups, 1):
        for item in group:
            day_by_word[item.word] = day_num

        distinct_pos_sum += len({item.primary_pos for item in group})
        concrete_set = {item.topic for item in group if item.topic not in GENERAL_TOPICS}
        if len(concrete_set) == 0:
            general_only += 1
        elif len(concrete_set) == 1:
            single_concrete += 1
        elif len(concrete_set) == 2:
            t1, t2 = sorted(concrete_set)
            if t2 in COMPATIBLE_TOPIC_PAIRS.get(t1, ()) or t1 in COMPATIBLE_TOPIC_PAIRS.get(t2, ()):
                compatible_pair += 1
            else:
                mixed_unrelated += 1
        else:
            mixed_unrelated += 1

        for i in range(len(group)):
            if _conflicts_with_group(group[i], group[i + 1 :], roots):
                collisions += 1

    total_days = len(all_groups)
    stats: dict[str, object] = {
        "total_days": total_days,
        "words_per_day": words_per_day,
        "single_concrete_topic_days": single_concrete,
        "compatible_pair_days": compatible_pair,
        "general_only_days": general_only,
        "mixed_unrelated_days": mixed_unrelated,
        "same_family_collisions": collisions,
        "avg_distinct_pos_per_day": round(distinct_pos_sum / total_days, 2) if total_days else 0,
    }
    return ScheduleResult(day_by_word=day_by_word, stats=stats)
