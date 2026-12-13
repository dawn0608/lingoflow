"""Parse ECDICT translations into clean reference senses."""

from __future__ import annotations

import re
from dataclasses import dataclass

from opencc import OpenCC

from .config import ALLOWED_POS, CJK_RE, POS_ALIASES

_CONVERTER = OpenCC("t2s")

_POS_RE = re.compile(
    r"(?<![A-Za-z])(n|vt|vi|v|adj|adv|a|ad|prep|conj|pron|num|int|interj)\.\s*",
    re.IGNORECASE,
)
_DOMAIN_RE = re.compile(r"\[[^\]]+\]")
_ANGLE_TAG_RE = re.compile(r"<[^>]+>")
_SEGMENT_SPLIT_RE = re.compile(r"[;；,，]")
_SPACE_RE = re.compile(r"\s+")
_ASCII_NOTE_RE = re.compile(r"[（(]\s*[A-Za-z0-9 .,'\-/]+\s*[)）]")
_EDGE_PUNCT = " \t\r\n.;；,，:：-—"
_NOISE_MARKERS = (
    "男子名",
    "女子名",
    "人名",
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
    "该命令",
    "命令处理器",
    "应用接口模块",
    "合并成一个文件",
    "以行为单位",
)


@dataclass(frozen=True, slots=True)
class Sense:
    pos: str
    cn: tuple[str, ...]


def to_simplified(text: str) -> str:
    return _CONVERTER.convert(text)


def normalize_pos(raw: str) -> str | None:
    return POS_ALIASES.get(raw.lower().rstrip("."))


def _line_prefix(text: str, index: int) -> str:
    start = text.rfind("\n", 0, index) + 1
    return text[start:index]


def _clean_segment(segment: str) -> str | None:
    segment = _ANGLE_TAG_RE.sub("", segment).strip(_EDGE_PUNCT)
    if not segment or "[" in segment or "]" in segment:
        return None
    if segment.count("（") != segment.count("）") or segment.count("(") != segment.count(")"):
        return None
    if any(marker in segment for marker in _NOISE_MARKERS):
        return None
    segment = _ASCII_NOTE_RE.sub("", segment)
    segment = _SPACE_RE.sub(" ", segment).strip(_EDGE_PUNCT)
    if not segment or not CJK_RE.search(segment):
        return None
    # Drop segments that concatenate unrelated phrases with whitespace (legacy DOS/glossary junk).
    if " " in segment:
        segment = segment.split(" ", 1)[0].strip(_EDGE_PUNCT)
        if not segment or not CJK_RE.search(segment):
            return None
    segment = to_simplified(segment)
    if len(segment) > 32:
        segment = segment[:32].rstrip("，,；; ")
    if not CJK_RE.search(segment):
        return None
    return segment


def parse_senses(translation: str) -> list[Sense]:
    """Turn an ECDICT ``translation`` field into at most three unified-POS senses."""

    text = translation.replace("\\n", "\n").replace("\r\n", "\n")
    matches = list(_POS_RE.finditer(text))
    if not matches:
        return []

    grouped: dict[str, list[str]] = {}
    order: list[str] = []

    for index, match in enumerate(matches):
        pos = normalize_pos(match.group(1))
        if pos is None or pos not in ALLOWED_POS:
            continue
        if _DOMAIN_RE.search(_line_prefix(text, match.start())):
            continue

        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body_lines = [
            line.strip()
            for line in text[match.end() : end].split("\n")
            if line.strip() and not line.strip().startswith("[")
        ]
        body = " ".join(body_lines)
        for raw_segment in _SEGMENT_SPLIT_RE.split(body):
            cleaned = _clean_segment(raw_segment)
            if cleaned is None:
                continue
            if pos not in grouped:
                grouped[pos] = []
                order.append(pos)
            if cleaned not in grouped[pos] and len(grouped[pos]) < 3:
                grouped[pos].append(cleaned)

    senses: list[Sense] = []
    for pos in order[:3]:
        values = grouped.get(pos, [])
        if values:
            senses.append(Sense(pos=pos, cn=tuple(values[:3])))
    return senses
