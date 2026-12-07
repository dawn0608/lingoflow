"""Tatoeba English-Chinese example matching."""

from __future__ import annotations

import bz2
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import (
    CJK_RE,
    EMAIL_RE,
    SENSITIVE_WORDS,
    TATOEBA_CMN_SENTENCES,
    TATOEBA_ENG_SENTENCES,
    TATOEBA_EXAMPLES_PATH,
    TATOEBA_LINKS,
    TATOEBA_NAMES,
    TATOEBA_URLS,
    TOKEN_RE,
    URL_RE,
    WORD_RE,
)
from .ecdict import download_file
from .schema import Example
from .selection import Candidate
from .senses import to_simplified


@dataclass(frozen=True, slots=True)
class TatoebaCandidate:
    score: int
    word: str
    eng_id: int
    cmn_id: int


def download_tatoeba() -> None:
    for path, url in TATOEBA_URLS.items():
        download_file(url, path)


def load_chinese_sentences(path: Path = TATOEBA_CMN_SENTENCES) -> dict[int, str]:
    sentences: dict[int, str] = {}
    with bz2.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t", 2)
            if len(parts) != 3:
                continue
            sid_text, lang, text = parts
            if lang != "cmn":
                continue
            try:
                sid = int(sid_text)
            except ValueError:
                continue
            simplified = to_simplified(text.strip())
            if simplified:
                sentences[sid] = simplified
    return sentences


def load_links(cmn_sentences: dict[int, str], path: Path = TATOEBA_LINKS) -> dict[int, list[int]]:
    """Return ``eng_id -> [cmn_id, ...]`` regardless of column order."""

    cmn_ids = set(cmn_sentences)
    links: dict[int, list[int]] = {}
    with bz2.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                first, second = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if first in cmn_ids:
                eng_id, cmn_id = second, first
            elif second in cmn_ids:
                eng_id, cmn_id = first, second
            else:
                continue
            values = links.setdefault(eng_id, [])
            if cmn_id not in values:
                values.append(cmn_id)
    return links


def simple_forms(word: str) -> set[str]:
    forms = {word, f"{word}s", f"{word}es", f"{word}ed", f"{word}ing", f"{word}ly"}
    if word.endswith("y") and len(word) > 3:
        forms.add(f"{word[:-1]}ies")
        forms.add(f"{word[:-1]}ied")
    if word.endswith("e"):
        forms.add(f"{word}d")
        forms.add(f"{word[:-1]}ing")
    return {form for form in forms if WORD_RE.fullmatch(form)}


def build_form_map(candidates: list[Candidate]) -> dict[str, set[str]]:
    form_map: dict[str, set[str]] = {}
    for candidate in candidates:
        forms = set(candidate.forms)
        if len(forms) <= 1:
            forms |= simple_forms(candidate.word)
        for form in forms:
            form_map.setdefault(form, set()).add(candidate.word)
    return form_map


def scan_english_sentences(
    form_map: dict[str, set[str]], path: Path = TATOEBA_ENG_SENTENCES
) -> dict[int, tuple[str, set[str]]]:
    matched_sentences: dict[int, tuple[str, set[str]]] = {}
    forms = set(form_map)
    with bz2.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t", 2)
            if len(parts) != 3:
                continue
            sid_text, lang, text = parts
            if lang != "eng":
                continue
            text = text.strip()
            word_count = len(text.split())
            if word_count < 5 or word_count > 25:
                continue
            tokens = set(TOKEN_RE.findall(text.lower()))
            matched = tokens & forms
            if not matched:
                continue
            try:
                sid = int(sid_text)
            except ValueError:
                continue
            matched_sentences[sid] = (text, matched)
    return matched_sentences


def is_valid_english(text: str) -> bool:
    text = text.strip()
    if not text or "\n" in text or "\t" in text:
        return False
    if URL_RE.search(text) or EMAIL_RE.search(text) or CJK_RE.search(text):
        return False
    if not text[0].isupper() and text[0] not in "\"'":
        return False
    if text[-1] not in ".?!":
        return False
    words = text.split()
    if not 5 <= len(words) <= 25:
        return False
    tokens = set(TOKEN_RE.findall(text.lower()))
    if tokens & SENSITIVE_WORDS:
        return False
    return "tatoeba" not in tokens


def is_valid_chinese(text: str) -> bool:
    text = text.strip()
    if not text or not 2 <= len(text) <= 100:
        return False
    if len(CJK_RE.findall(text)) < 2:
        return False
    if URL_RE.search(text):
        return False
    return len(TOKEN_RE.findall(text)) <= 10


def _score(word: str, form: str, en: str, zh: str) -> int:
    score = 5 if form == word else 2
    word_count = len(en.split())
    if 7 <= word_count <= 18:
        score += 3
    elif 5 <= word_count <= 25:
        score += 1
    tokens = set(TOKEN_RE.findall(en.lower()))
    score -= min(3, len(tokens & TATOEBA_NAMES))
    if 5 <= len(zh) <= 40:
        score += 1
    return score


def match_examples(
    candidates: list[Candidate],
    matched_sentences: dict[int, tuple[str, set[str]]],
    links: dict[int, list[int]],
    cmn_sentences: dict[int, str],
    *,
    limit_per_word: int = 5,
) -> tuple[dict[str, Example], dict[str, object]]:
    form_map = build_form_map(candidates)
    per_word: dict[str, list[TatoebaCandidate]] = {}

    for eng_id, (en, matched_forms) in matched_sentences.items():
        if not is_valid_english(en):
            continue
        valid_translations = [
            (cmn_id, cmn_sentences[cmn_id])
            for cmn_id in links.get(eng_id, [])[:5]
            if cmn_id in cmn_sentences and is_valid_chinese(cmn_sentences[cmn_id])
        ]
        if not valid_translations:
            continue
        for form in matched_forms:
            for word in form_map.get(form, ()):
                best_cmn = max(
                    valid_translations,
                    key=lambda item: _score(word, form, en, item[1]),
                )
                score = _score(word, form, en, best_cmn[1])
                per_word.setdefault(word, []).append(
                    TatoebaCandidate(
                        score=score,
                        word=word,
                        eng_id=eng_id,
                        cmn_id=best_cmn[0],
                    )
                )

    for items in per_word.values():
        items.sort(key=lambda item: (-item.score, item.eng_id, item.cmn_id))
        del items[limit_per_word:]

    used_sentences: set[int] = set()
    examples: dict[str, Example] = {}
    # Give words with fewer candidates the first pick to reduce waste.
    for word in sorted(per_word, key=lambda value: len(per_word[value])):
        for item in per_word[word]:
            if item.eng_id in used_sentences:
                continue
            en = matched_sentences[item.eng_id][0]
            zh = cmn_sentences[item.cmn_id]
            examples[word] = Example(
                en=en,
                zh=zh,
                source="tatoeba",
                source_id=f"eng:{item.eng_id}/cmn:{item.cmn_id}",
            )
            used_sentences.add(item.eng_id)
            break

    stats: dict[str, object] = {
        "candidates": len(candidates),
        "matched_words": len(per_word),
        "examples": len(examples),
        "coverage": round(len(examples) / len(candidates), 4) if candidates else 0.0,
        "used_sentences": len(used_sentences),
        "source_counts": dict(Counter(example.source for example in examples.values())),
    }
    return examples, stats


def write_examples(path: Path, examples: dict[str, Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for word in sorted(examples):
            payload = {
                "word": word,
                "example": examples[word].model_dump(exclude_none=True),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_examples(path: Path = TATOEBA_EXAMPLES_PATH) -> dict[str, Example]:
    if not path.exists():
        return {}
    examples: dict[str, Example] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            examples[str(data["word"])] = Example.model_validate(data["example"])
    return examples
