"""Filter ECDICT records and select the final vocabulary candidates."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .config import (
    DEFAULT_RESERVE,
    DEFAULT_TARGET,
    DEFAULT_TRAVEL_CAP,
    GENERAL_FREQ_LIMIT,
    MIN_TAG_COUNTS,
    SENSITIVE_WORDS,
    STOPWORDS,
    TARGET_TAGS,
    TRAVEL_WORDS_PATH,
    WORD_RE,
)
from .ecdict import EcdictRecord, normalize_phonetic, parse_exchange
from .senses import Sense, parse_senses


@dataclass(slots=True)
class Candidate:
    word: str
    phonetic: str
    senses: tuple[Sense, ...]
    tags: frozenset[str]
    freq_rank: int
    collins: int
    oxford: int
    forms: frozenset[str]

    def sort_key(self) -> tuple[int, int, int, str]:
        return (self.freq_rank, -self.collins, -self.oxford, self.word)

    def priority_key(self) -> tuple[int, int, int, int, str]:
        if "cet4" in self.tags:
            group = 0
        elif "cet6" in self.tags:
            group = 1
        elif "travel" in self.tags:
            group = 2
        elif "ielts" in self.tags or "toefl" in self.tags:
            group = 3
        else:
            group = 4
        return (group, self.freq_rank, -self.collins, -self.oxford, self.word)

    def to_json(self) -> dict[str, object]:
        return {
            "word": self.word,
            "phonetic": self.phonetic,
            "senses": [{"pos": sense.pos, "cn": list(sense.cn)} for sense in self.senses],
            "tags": sorted(self.tags),
            "freq_rank": self.freq_rank,
            "collins": self.collins,
            "oxford": self.oxford,
            "forms": sorted(self.forms),
        }


def _int_field(data: dict[str, object], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def candidate_from_json(data: dict[str, object]) -> Candidate:
    raw_word = data.get("word")
    word = raw_word if isinstance(raw_word, str) else ""
    if not word:
        raise ValueError("candidate is missing word")

    raw_senses = data.get("senses")
    senses: list[Sense] = []
    if isinstance(raw_senses, list):
        for item in raw_senses:
            if not isinstance(item, dict):
                continue
            pos = item.get("pos")
            cn = item.get("cn")
            if isinstance(pos, str) and isinstance(cn, list):
                senses.append(Sense(pos=pos, cn=tuple(str(value) for value in cn)))

    raw_tags = data.get("tags")
    tags = frozenset(str(tag) for tag in raw_tags) if isinstance(raw_tags, list) else frozenset()
    raw_forms = data.get("forms")
    forms = (
        frozenset(str(form) for form in raw_forms) if isinstance(raw_forms, list) else frozenset()
    )
    if word not in forms:
        forms = forms | {word}

    return Candidate(
        word=word,
        phonetic=str(data.get("phonetic", "")),
        senses=tuple(senses),
        tags=tags,
        freq_rank=_int_field(data, "freq_rank", 1_000_000),
        collins=_int_field(data, "collins", 0),
        oxford=_int_field(data, "oxford", 0),
        forms=forms,
    )


def _better(left: Candidate, right: Candidate) -> bool:
    left_key = (
        len(left.tags),
        -left.freq_rank,
        left.collins,
        left.oxford,
        len(left.senses),
        left.word,
    )
    right_key = (
        len(right.tags),
        -right.freq_rank,
        right.collins,
        right.oxford,
        len(right.senses),
        right.word,
    )
    return left_key > right_key


def build_candidates(
    records: Iterable[EcdictRecord],
    travel_words: set[str],
) -> dict[str, Candidate]:
    """Parse and filter ECDICT records, keeping the best duplicate per word."""

    best: dict[str, Candidate] = {}
    target_set = set(TARGET_TAGS)
    for record in records:
        word = record.word.strip()
        if not WORD_RE.fullmatch(word):
            continue
        if word in STOPWORDS or word in SENSITIVE_WORDS:
            continue

        tags = set(record.tags) & target_set
        if word in travel_words:
            tags.add("travel")
        if not tags:
            if record.freq_rank > GENERAL_FREQ_LIMIT:
                continue
            tags.add("general")

        phonetic = normalize_phonetic(record.phonetic_raw)
        if phonetic is None:
            continue
        senses = parse_senses(record.translation)
        if not senses:
            continue

        forms = parse_exchange(record.exchange_raw)
        forms.add(word)
        candidate = Candidate(
            word=word,
            phonetic=phonetic,
            senses=tuple(senses),
            tags=frozenset(tags),
            freq_rank=record.freq_rank,
            collins=record.collins,
            oxford=record.oxford,
            forms=frozenset(forms),
        )
        existing = best.get(word)
        if existing is None or _better(candidate, existing):
            best[word] = candidate
    return best


def load_travel_words(path: Path = TRAVEL_WORDS_PATH) -> set[str]:
    if not path.exists():
        return set()
    words: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        word = line.strip().lower()
        if not word or word.startswith("#"):
            continue
        if WORD_RE.fullmatch(word):
            words.add(word)
    return words


def select_candidates(
    candidates: dict[str, Candidate],
    *,
    target: int = DEFAULT_TARGET,
    reserve_size: int = DEFAULT_RESERVE,
    travel_cap: int = DEFAULT_TRAVEL_CAP,
) -> tuple[list[Candidate], list[Candidate], dict[str, object]]:
    selected: dict[str, Candidate] = {}
    order: list[str] = []

    def add(candidate: Candidate) -> bool:
        if len(selected) >= target or candidate.word in selected:
            return False
        selected[candidate.word] = candidate
        order.append(candidate.word)
        return True

    def missing_with_tag(tag: str) -> list[Candidate]:
        return sorted(
            (
                candidate
                for candidate in candidates.values()
                if tag in candidate.tags and candidate.word not in selected
            ),
            key=Candidate.sort_key,
        )

    cet4 = sorted(
        (c for c in candidates.values() if "cet4" in c.tags),
        key=Candidate.sort_key,
    )
    for candidate in cet4:
        if len(selected) >= target:
            break
        add(candidate)

    cet6 = sorted(
        (c for c in candidates.values() if "cet6" in c.tags),
        key=Candidate.sort_key,
    )
    for candidate in cet6:
        if len(selected) >= target:
            break
        add(candidate)

    # Guarantee a meaningful IELTS/TOEFL presence even if CET lists are large.
    for tag in ("ielts", "toefl"):
        current = sum(1 for candidate in selected.values() if tag in candidate.tags)
        if current >= MIN_TAG_COUNTS[tag]:
            continue
        for candidate in missing_with_tag(tag):
            if current >= MIN_TAG_COUNTS[tag] or len(selected) >= target:
                break
            if add(candidate):
                current += 1

    travel_added = 0
    for candidate in missing_with_tag("travel"):
        if len(selected) >= target or travel_added >= travel_cap:
            break
        if add(candidate):
            travel_added += 1

    remaining = sorted(
        (
            candidate
            for candidate in candidates.values()
            if candidate.word not in selected and any(tag in candidate.tags for tag in TARGET_TAGS)
        ),
        key=Candidate.sort_key,
    )
    for candidate in remaining:
        if len(selected) >= target:
            break
        add(candidate)

    general = sorted(
        (
            candidate
            for candidate in candidates.values()
            if "general" in candidate.tags and candidate.word not in selected
        ),
        key=Candidate.sort_key,
    )
    for candidate in general:
        if len(selected) >= target:
            break
        add(candidate)

    selected_list = [selected[word] for word in order]
    reserve_pool = sorted(
        (candidate for candidate in candidates.values() if candidate.word not in selected),
        key=Candidate.priority_key,
    )
    reserve_list = reserve_pool[:reserve_size]

    tag_counts = Counter(tag for candidate in selected_list for tag in candidate.tags)
    stats: dict[str, object] = {
        "target": target,
        "selected": len(selected_list),
        "reserve": len(reserve_list),
        "tag_counts": dict(sorted(tag_counts.items())),
        "shortfall": max(0, target - len(selected_list)),
        "minimums_met": {
            tag: tag_counts.get(tag, 0) >= minimum for tag, minimum in MIN_TAG_COUNTS.items()
        },
    }
    return selected_list, reserve_list, stats


def write_candidates(path: Path, candidates: list[Candidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(json.dumps(candidate.to_json(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_candidates(path: Path) -> list[Candidate]:
    candidates: list[Candidate] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            candidates.append(candidate_from_json(json.loads(line)))
    return candidates
