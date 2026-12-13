"""High-quality vocabulary selection, spelling deduplication, and difficulty leveling."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .config import (
    DEFAULT_RESERVE,
    DEFAULT_TARGET,
    EXAM_TAGS,
    EXTRA_EXCLUDED_WORDS,
    LEVEL_TARGET_RATIOS,
    MAX_PRACTICAL_FREQ_RANK,
    MIN_TAG_COUNTS,
    MODERN_WORDS_PATH,
    SENSITIVE_WORDS,
    SPELLING_VARIANT_TO_PREFERRED,
    STOPWORDS,
    TRAVEL_WORDS_PATH,
    UNKNOWN_FREQ,
    WORD_RE,
)
from .ecdict import EcdictRecord, parse_exchange
from .ipa import resolve_phonetic
from .senses import Sense, parse_senses

_VARIANT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"isation$"), "ization"),
    (re.compile(r"ise$"), "ize"),
    (re.compile(r"ising$"), "izing"),
    (re.compile(r"ised$"), "ized"),
    (re.compile(r"our(s|ed|ing|ful|less|able)?$"), r"or\1"),
    (re.compile(r"metre(s)?$"), r"meter\1"),
    (re.compile(r"logue(s)?$"), r"log\1"),
)

_PROPER_NOUN_TRANSLATION_MARKERS = (
    "男子名",
    "女子名",
    "（人名",
    "(人名",
    "姓氏",
    "地名",
    "城名",
    "国名",
    "河名",
    "山名",
    "（商标",
    "(商标",
    "品牌名",
    "教名",
    "族人",
)


@dataclass(slots=True)
class Candidate:
    word: str
    phonetic: str | None
    senses: tuple[Sense, ...]
    tags: frozenset[str]
    raw_tags: frozenset[str]
    rank: int
    level: int
    collins: int
    oxford: int
    forms: frozenset[str]
    lemma: str | None = None
    inflection_codes: str = ""
    curated: bool = False

    def selection_key(self) -> tuple[int, int, int, int, int, str]:
        """Priority order for selecting the top 8,000 most useful words."""

        if self.curated:
            tier = 0
        elif "cet4" in self.tags:
            tier = 1
        elif "oxford" in self.tags:
            tier = 2
        elif "cet6" in self.tags:
            tier = 3
        elif "ielts" in self.tags or "toefl" in self.tags:
            tier = 4
        else:
            tier = 5
        return (
            tier,
            -len(self.tags),
            -self.collins,
            self.rank,
            -self.oxford,
            self.word,
        )

    def difficulty_score(self) -> tuple[float, int, str]:
        """Continuous difficulty score (smaller = easier/more familiar) for 5-tier grading."""

        # Anchor difficulty on exam tier + Oxford/Collins authority + corpus frequency rank.
        score = 0.0
        if "zk" in self.raw_tags:
            score -= 18.0
        if "gk" in self.raw_tags:
            score -= 12.0
        if "oxford" in self.tags:
            score -= 15.0
        if "cet4" in self.tags:
            score -= 14.0
        elif "cet6" in self.tags:
            score += 4.0
        elif "ielts" in self.tags or "toefl" in self.tags:
            score += 14.0

        if "gre" in self.raw_tags and "cet4" not in self.tags:
            score += 8.0

        # Collins 5-star is easiest, 0-star is hardest.
        score += (5 - min(self.collins, 5)) * 4.5
        # Normalized frequency rank contribution (0..30).
        clamped_rank = min(max(self.rank, 1), 25_000)
        score += (clamped_rank / 25_000) * 30.0
        return (round(score, 4), self.rank, self.word)

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "word": self.word,
            "phonetic": self.phonetic,
            "senses": [{"pos": sense.pos, "cn": list(sense.cn)} for sense in self.senses],
            "tags": sorted(self.tags),
            "raw_tags": sorted(self.raw_tags),
            "rank": self.rank,
            "level": self.level,
            "collins": self.collins,
            "oxford": self.oxford,
            "forms": sorted(self.forms),
            "curated": self.curated,
        }
        if self.lemma is not None:
            payload["lemma"] = self.lemma
        if self.inflection_codes:
            payload["inflection_codes"] = self.inflection_codes
        return payload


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
    raw_all_tags = data.get("raw_tags")
    all_tags = (
        frozenset(str(tag) for tag in raw_all_tags) if isinstance(raw_all_tags, list) else tags
    )
    raw_forms = data.get("forms")
    forms = (
        frozenset(str(form) for form in raw_forms if str(form) != word)
        if isinstance(raw_forms, list)
        else frozenset()
    )
    raw_phonetic = data.get("phonetic")
    phonetic = str(raw_phonetic) if isinstance(raw_phonetic, str) and raw_phonetic else None
    raw_lemma = data.get("lemma")
    lemma = str(raw_lemma) if isinstance(raw_lemma, str) and raw_lemma else None

    return Candidate(
        word=word,
        phonetic=phonetic,
        senses=tuple(senses),
        tags=tags,
        raw_tags=all_tags,
        rank=_int_field(data, "rank", UNKNOWN_FREQ),
        level=_int_field(data, "level", 3),
        collins=_int_field(data, "collins", 0),
        oxford=_int_field(data, "oxford", 0),
        forms=forms,
        lemma=lemma,
        inflection_codes=str(data.get("inflection_codes", "")),
        curated=bool(data.get("curated", False)),
    )


def load_word_list(path: Path) -> set[str]:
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


def load_travel_words(path: Path = TRAVEL_WORDS_PATH) -> set[str]:
    return load_word_list(path)


def load_modern_words(path: Path = MODERN_WORDS_PATH) -> set[str]:
    return load_word_list(path)


def _is_proper_noun_entry(translation: str) -> bool:
    first_line = translation.replace("\\n", "\n").split("\n", 1)[0]
    return any(marker in first_line for marker in _PROPER_NOUN_TRANSLATION_MARKERS)


def _effective_rank(raw_rank: int, *, collins: int, curated: bool) -> int:
    if raw_rank < UNKNOWN_FREQ:
        return raw_rank
    if curated:
        return 5500
    if collins >= 3:
        return 6000
    if collins >= 1:
        return 12000
    return 18000


def _better(left: Candidate, right: Candidate) -> bool:
    left_key = (
        int(left.phonetic is not None),
        len(left.tags),
        -left.rank,
        left.collins,
        left.oxford,
        len(left.senses),
        left.word,
    )
    right_key = (
        int(right.phonetic is not None),
        len(right.tags),
        -right.rank,
        right.collins,
        right.oxford,
        len(right.senses),
        right.word,
    )
    return left_key > right_key


def _preferred_spelling(word: str, pool: dict[str, Candidate]) -> str | None:
    explicit = SPELLING_VARIANT_TO_PREFERRED.get(word)
    if explicit and explicit != word and explicit in pool:
        return explicit
    for pattern, replacement in _VARIANT_PATTERNS:
        if pattern.search(word):
            preferred = pattern.sub(replacement, word)
            if preferred != word and preferred in pool:
                return preferred
    return None


def _deduplicate_spelling_variants(candidates: dict[str, Candidate]) -> dict[str, Candidate]:
    """Drop secondary UK/variant spellings when the mainstream US spelling is present."""

    cleaned = dict(candidates)
    for word in list(cleaned):
        preferred = _preferred_spelling(word, cleaned)
        if preferred is None:
            continue
        variant = cleaned.pop(word)
        target = cleaned[preferred]
        target.tags = target.tags | variant.tags
        target.raw_tags = target.raw_tags | variant.raw_tags
        target.curated = target.curated or variant.curated
        if variant.rank < target.rank:
            target.rank = variant.rank
    return cleaned


def _drop_redundant_inflections(candidates: dict[str, Candidate]) -> dict[str, Candidate]:
    """Drop inflected forms whose base lemma is present unless they have strong standalone usage."""

    cleaned = dict(candidates)
    for word in list(cleaned):
        cand = cleaned[word]
        if cand.curated or cand.lemma is None or cand.lemma not in cleaned:
            continue
        # Keep inflections with strong standalone adj/n/prep/conj usage (e.g. advanced, regarding).
        poses = {sense.pos for sense in cand.senses}
        has_standalone_pos = bool(poses & {"adj.", "n.", "prep.", "conj."})
        is_pure_plural_or_3rd = cand.inflection_codes in {"s", "3", "3s", "s3"}
        if is_pure_plural_or_3rd and cand.collins == 0 and cand.oxford == 0:
            cleaned.pop(word)
            continue
        if not has_standalone_pos:
            cleaned.pop(word)
            continue
        if cand.collins < 1 and cand.oxford == 0 and "cet4" not in cand.tags:
            cleaned.pop(word)
    return cleaned


def build_candidates(
    records: Iterable[EcdictRecord],
    ipa_map: dict[str, str],
    travel_words: set[str],
    modern_words: set[str] | None = None,
) -> dict[str, Candidate]:
    """Build a clean, authoritative vocabulary pool free of proper nouns and dead words."""

    modern_set = modern_words or set()
    curated_all = travel_words | modern_set
    exam_set = set(EXAM_TAGS)
    excluded = STOPWORDS | SENSITIVE_WORDS | EXTRA_EXCLUDED_WORDS
    best: dict[str, Candidate] = {}

    for record in records:
        word = record.word.strip()
        if not WORD_RE.fullmatch(word) or word in excluded:
            continue

        is_travel = word in travel_words
        is_modern = word in modern_set
        is_curated = is_travel or is_modern

        tags = set(record.tags) & exam_set
        if record.oxford == 1:
            tags.add("oxford")
        if is_travel:
            tags.add("travel")

        # Require membership in an authoritative learning list (exam / Oxford / curated).
        # This prevents unlabelled proper nouns, surnames, and raw inflections from sneaking in.
        if not tags and not is_curated:
            continue

        if not is_curated and _is_proper_noun_entry(record.translation):
            continue

        raw_rank = record.freq_rank
        has_practical_freq = (
            is_curated
            or record.collins >= 1
            or record.oxford == 1
            or raw_rank <= MAX_PRACTICAL_FREQ_RANK
            or ("cet4" in tags and raw_rank <= 25_000)
        )
        if not has_practical_freq:
            continue

        phonetic = resolve_phonetic(word, ipa_map, record.phonetic_raw)
        if phonetic is None and not is_curated:
            continue

        senses = parse_senses(record.translation)
        if not senses and not is_curated:
            continue

        exchange = parse_exchange(record.exchange_raw, word=word)
        eff_rank = _effective_rank(raw_rank, collins=record.collins, curated=is_curated)

        candidate = Candidate(
            word=word,
            phonetic=phonetic,
            senses=tuple(senses),
            tags=frozenset(tags),
            raw_tags=record.tags,
            rank=eff_rank,
            level=3,
            collins=record.collins,
            oxford=record.oxford,
            forms=exchange.forms,
            lemma=exchange.lemma,
            inflection_codes=exchange.inflection_codes,
            curated=is_curated,
        )
        existing = best.get(word)
        if existing is None or _better(candidate, existing):
            best[word] = candidate

    # Include curated modern/travel words absent from ECDICT (e.g. podcast, onboarding).
    for word in sorted(curated_all):
        if word in best or word in excluded:
            continue
        phonetic = resolve_phonetic(word, ipa_map, "")
        tags = frozenset({"travel"}) if word in travel_words else frozenset()
        best[word] = Candidate(
            word=word,
            phonetic=phonetic,
            senses=(),
            tags=tags,
            raw_tags=tags,
            rank=5500,
            level=3,
            collins=0,
            oxford=0,
            forms=frozenset(),
            lemma=None,
            inflection_codes="",
            curated=True,
        )

    best = _deduplicate_spelling_variants(best)
    best = _drop_redundant_inflections(best)
    return best


def assign_progressive_levels(candidates: list[Candidate]) -> None:
    """Assign exact 5-level progressive tiers (20/25/25/20/10%) by continuous difficulty score."""

    if not candidates:
        return
    ordered = sorted(candidates, key=Candidate.difficulty_score)
    total = len(ordered)

    counts = {lvl: round(total * ratio) for lvl, ratio in LEVEL_TARGET_RATIOS.items()}
    counts[3] += total - sum(counts.values())

    cursor = 0
    for lvl in range(1, 6):
        end = cursor + counts[lvl]
        for cand in ordered[cursor:end]:
            cand.level = lvl
        cursor = end


def select_candidates(
    candidates: dict[str, Candidate],
    *,
    target: int = DEFAULT_TARGET,
    reserve_size: int = DEFAULT_RESERVE,
) -> tuple[list[Candidate], list[Candidate], dict[str, object]]:
    """Select the top *target* high-utility words first, then grade into progressive levels 1-5."""

    ranked = sorted(candidates.values(), key=Candidate.selection_key)
    selected = ranked[:target]
    reserve = ranked[target : target + reserve_size]

    # Assign exact 1-5 progressive tiers across the selected set, and score reserve similarly.
    assign_progressive_levels(selected)
    assign_progressive_levels(reserve)

    # Order selected progressively from easiest Level 1 to advanced Level 5.
    selected.sort(key=lambda cand: (cand.level, cand.rank, cand.word))

    tag_counts = Counter(tag for cand in selected for tag in cand.tags)
    level_counts = Counter(cand.level for cand in selected)
    missing_ipa = sum(1 for cand in selected if cand.phonetic is None)
    stats: dict[str, object] = {
        "target": target,
        "selected": len(selected),
        "reserve": len(reserve),
        "shortfall": max(0, target - len(selected)),
        "level_counts": {str(lvl): level_counts.get(lvl, 0) for lvl in range(1, 6)},
        "tag_counts": dict(sorted(tag_counts.items())),
        "curated_included": sum(1 for cand in selected if cand.curated),
        "missing_ipa_for_llm": missing_ipa,
        "minimums_met": {
            tag: tag_counts.get(tag, 0) >= minimum for tag, minimum in MIN_TAG_COUNTS.items()
        },
    }
    return selected, reserve, stats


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
