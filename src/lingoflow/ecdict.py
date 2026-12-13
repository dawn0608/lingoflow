"""ECDICT and ipa-dict download and parsing helpers."""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import (
    ECDICT_PATH,
    ECDICT_URL,
    IPA_DICT_PATH,
    IPA_DICT_URL,
    UNKNOWN_FREQ,
    WORD_RE,
)

_VOWELS = frozenset("aeiou")
_FORM_RE = re.compile(r"^[a-z]{2,25}$")


@dataclass(frozen=True, slots=True)
class ExchangeInfo:
    """Structured morphology extracted from ECDICT's ``exchange`` column."""

    forms: frozenset[str]
    lemma: str | None
    inflection_codes: str


@dataclass(slots=True)
class EcdictRecord:
    word: str
    phonetic_raw: str
    translation: str
    tags: frozenset[str]
    bnc: int
    frq: int
    collins: int
    oxford: int
    exchange_raw: str

    @property
    def freq_rank(self) -> int:
        ranks = [rank for rank in (self.bnc, self.frq) if rank > 0]
        return min(ranks) if ranks else UNKNOWN_FREQ


def download_file(url: str, dest: Path, *, timeout: float = 180.0) -> None:
    """Download *url* to *dest*, skipping an existing non-empty file."""

    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                handle.write(chunk)
    tmp.replace(dest)


def download_ecdict(dest: Path = ECDICT_PATH) -> None:
    download_file(ECDICT_URL, dest)


def download_ipa_dict(dest: Path = IPA_DICT_PATH) -> None:
    download_file(IPA_DICT_URL, dest)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_int(value: str | None) -> int:
    if not value:
        return 0
    text = value.strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def parse_tags(raw: str | None) -> frozenset[str]:
    return frozenset((raw or "").split())


def parse_exchange(raw: str, *, word: str = "") -> ExchangeInfo:
    """Parse ECDICT's ``exchange`` column into inflected forms and lemma info.

    Example: ``0:abandon/1:dp/p:abandoned/d:abandoned`` or
    ``p:abandoned/i:abandoning/3:abandons/d:abandoned``.
    """

    forms: set[str] = set()
    lemma: str | None = None
    inflection_codes = ""
    base_word = word.strip().lower()

    for part in raw.split("/"):
        if ":" not in part:
            continue
        code, value = part.split(":", 1)
        code = code.strip()
        value = value.strip()
        if code == "0":
            candidate_lemma = value.lower()
            if WORD_RE.fullmatch(candidate_lemma) and candidate_lemma != base_word:
                lemma = candidate_lemma
            continue
        if code == "1":
            inflection_codes = value.lower()
            continue
        for token in re.split(r"[,，]", value):
            token = token.strip().lower()
            if _FORM_RE.fullmatch(token) and token != base_word:
                forms.add(token)

    return ExchangeInfo(
        forms=frozenset(forms),
        lemma=lemma,
        inflection_codes=inflection_codes,
    )


def simple_forms(word: str) -> set[str]:
    """Generate common regular English inflections (excluding *word* itself)."""

    forms: set[str] = set()
    if word.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(f"{word}es")
    elif word.endswith("y") and len(word) > 3 and word[-2] not in _VOWELS:
        forms.add(f"{word[:-1]}ies")
        forms.add(f"{word[:-1]}ied")
        forms.add(f"{word[:-1]}ier")
        forms.add(f"{word[:-1]}iest")
    else:
        forms.add(f"{word}s")

    if word.endswith("e"):
        forms.add(f"{word}d")
        if len(word) > 3 and not word.endswith(("ee", "ye", "oe")):
            forms.add(f"{word[:-1]}ing")
        forms.add(f"{word}r")
        forms.add(f"{word}st")
    else:
        forms.add(f"{word}ed")
        forms.add(f"{word}ing")
        forms.add(f"{word}er")
        forms.add(f"{word}est")

    forms.discard(word)
    return forms


def iter_records(path: Path = ECDICT_PATH) -> Iterator[EcdictRecord]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "word",
            "phonetic",
            "translation",
            "tag",
            "bnc",
            "frq",
            "collins",
            "oxford",
            "exchange",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"ECDICT missing columns: {sorted(missing)}")
        for row in reader:
            word = (row.get("word") or "").strip()
            if not word:
                continue
            yield EcdictRecord(
                word=word,
                phonetic_raw=(row.get("phonetic") or "").strip(),
                translation=(row.get("translation") or "").strip(),
                tags=parse_tags(row.get("tag")),
                bnc=_to_int(row.get("bnc")),
                frq=_to_int(row.get("frq")),
                collins=_to_int(row.get("collins")),
                oxford=_to_int(row.get("oxford")),
                exchange_raw=(row.get("exchange") or "").strip(),
            )
