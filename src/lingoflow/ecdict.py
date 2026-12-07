"""ECDICT download and parsing helpers."""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import ECDICT_PATH, ECDICT_URL, UNKNOWN_FREQ, WORD_RE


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


def parse_exchange(raw: str) -> set[str]:
    """Return inflected forms from ECDICT's ``exchange`` column.

    Example: ``p:abandoned/i:abandoning/3:abandons/d:abandoned``.
    """

    forms: set[str] = set()
    for part in raw.split("/"):
        if ":" not in part:
            continue
        _, value = part.split(":", 1)
        for token in re.split(r"[,，]", value):
            token = token.strip().lower()
            if WORD_RE.fullmatch(token):
                forms.add(token)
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


_VARIANT_RE = re.compile(r"\s*[;；]\s*")


def normalize_phonetic(raw: str) -> str | None:
    text = raw.strip().replace("\\", "")
    if not text:
        return None
    text = text.strip("[]/ ")
    text = _VARIANT_RE.split(text)[0].strip()
    if not text:
        return None
    if re.search(r"[一-鿿]", text):
        return None
    text = text.replace("'", "ˈ").replace("ә", "ə").replace(".", "ˌ").replace(":", "ː")
    text = re.sub(r"\s+", "", text)
    if len(text) < 2 or len(text) > 60:
        return None
    return f"/{text}/"
