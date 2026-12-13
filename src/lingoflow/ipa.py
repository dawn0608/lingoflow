"""Standard General American IPA loading, normalization, and validation."""

from __future__ import annotations

import re
from pathlib import Path

from .config import IPA_DICT_PATH, IPA_DICT_URL

# Strict whitelist of standard English IPA characters (no Cyrillic, caret, comma, etc.).
_IPA_ALLOWED_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzæɑɒɔəɛɜɪʊʌʃʒθðŋɡɹɚɝɫɾʔˈˌːˑ̩̯͡")
_SPLIT_VARIANT_RE = re.compile(r"\s*[,;；]\s*")


def is_valid_ipa(phonetic: str) -> bool:
    """Return True if *phonetic* is a clean single standard IPA string."""

    if not phonetic or not (phonetic.startswith("/") and phonetic.endswith("/")):
        return False
    body = phonetic[1:-1]
    if not 1 <= len(body) <= 45:
        return False
    if "/" in body:
        return False
    return all(ch in _IPA_ALLOWED_CHARS for ch in body)


def normalize_ipa(raw: str) -> str | None:
    """Normalize a standard IPA string (e.g. from ipa-dict) to ``/.../``."""

    text = raw.strip().replace("\\", "")
    if not text:
        return None
    # ipa-dict separates multiple pronunciations with ", " so take the primary one.
    first = _SPLIT_VARIANT_RE.split(text)[0].strip()
    body = first.strip("[]/ ")
    if not body:
        return None
    body = body.replace("'", "ˈ").replace("ә", "ə").replace(":", "ː").replace("g", "ɡ")
    body = re.sub(r"\s+", "", body)
    candidate = f"/{body}/"
    return candidate if is_valid_ipa(candidate) else None


def normalize_ecdict_ipa(raw: str) -> str | None:
    """Fallback cleaner for legacy ECDICT phonetic notation."""

    text = raw.strip().replace("\\", "")
    if not text:
        return None
    first = _SPLIT_VARIANT_RE.split(text)[0].strip()
    body = first.strip("[]/ ")
    if not body:
        return None
    # Fix known legacy ECDICT encoding quirks:
    # Cyrillic ye -> open-mid epsilon, caret -> script g, legacy schwa/stress/length marks.
    body = (
        body.replace("'", "ˈ")
        .replace("ә", "ə")
        .replace("є", "ɛ")
        .replace("^", "ɡ")
        .replace(".", "ˌ")
        .replace(":", "ː")
        .replace("g", "ɡ")
    )
    body = re.sub(r"\(([a-zəɹ]+)\)", r"\1", body)
    body = body.replace("-", "")
    body = re.sub(r"\s+", "", body)
    candidate = f"/{body}/"
    return candidate if is_valid_ipa(candidate) else None


def load_ipa_dict(path: Path = IPA_DICT_PATH) -> dict[str, str]:
    """Load ``open-dict-data/ipa-dict`` ``en_US.txt`` into ``{word: /ipa/}``."""

    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            word_raw, ipa_raw = line.split("\t", 1)
            word = word_raw.strip().lower()
            if not word or word in mapping:
                continue
            normalized = normalize_ipa(ipa_raw)
            if normalized is not None:
                mapping[word] = normalized
    return mapping


def resolve_phonetic(
    word: str,
    ipa_map: dict[str, str],
    ecdict_raw: str = "",
) -> str | None:
    """Resolve the single best standard General American IPA for *word*."""

    if word in ipa_map:
        return ipa_map[word]
    if ecdict_raw:
        return normalize_ecdict_ipa(ecdict_raw)
    return None


__all__ = [
    "IPA_DICT_PATH",
    "IPA_DICT_URL",
    "is_valid_ipa",
    "load_ipa_dict",
    "normalize_ecdict_ipa",
    "normalize_ipa",
    "resolve_phonetic",
]
