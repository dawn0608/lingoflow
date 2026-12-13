"""DeepSeek official OpenAI-compatible API client for batch vocabulary enrichment."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx

from .config import (
    CJK_RE,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    EMAIL_RE,
    LLM_BATCH_SIZE,
    LLM_CONCURRENCY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    POS_ALIASES,
    SENSITIVE_WORDS,
    TOKEN_RE,
    TOPICS,
    URL_RE,
)
from .ecdict import simple_forms
from .ipa import is_valid_ipa, normalize_ipa
from .schema import Collocation, Example, Pos, Sense, Topic
from .selection import Candidate
from .senses import to_simplified

LOGGER = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_ASCII_RE = re.compile(r"[A-Za-z]")
_SCENE_RE = re.compile(r"[^a-z0-9_]+")
_VALID_TOPICS = frozenset(TOPICS)


class GatewayError(RuntimeError):
    """Non-retryable API failure (bad credentials, missing endpoint, ...)."""


class RetryableGatewayError(RuntimeError):
    """API kept returning 429/5xx or transient network errors after retries."""


class TruncatedError(RuntimeError):
    """The model hit max_tokens before completing its JSON output."""


class PayloadError(RuntimeError):
    """The model returned text that is not valid JSON for this task."""


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return 0
    return 0


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit_tokens: int = 0
    requests: int = 0

    def add(self, values: Mapping[str, object] | None) -> None:
        if not values:
            return
        self.input_tokens += _as_int(values.get("prompt_tokens") or values.get("input_tokens"))
        self.output_tokens += _as_int(
            values.get("completion_tokens") or values.get("output_tokens")
        )
        self.cache_hit_tokens += _as_int(values.get("prompt_cache_hit_tokens"))
        self.requests += 1

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "requests": self.requests,
        }


@dataclass(frozen=True, slots=True)
class DeepSeekConfig:
    base_url: str
    api_key: str
    model: str
    endpoint: str

    @classmethod
    def from_env(cls) -> DeepSeekConfig:
        base_url = os.environ.get("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL).strip().rstrip("/")
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        model = os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_MODEL).strip() or DEEPSEEK_MODEL
        if not api_key:
            raise GatewayError(
                "缺少环境变量 DEEPSEEK_API_KEY；请通过进程环境变量注入 DeepSeek 官方密钥。"
            )
        endpoint = f"{base_url}/chat/completions"
        return cls(base_url=base_url, api_key=api_key, model=model, endpoint=endpoint)


@dataclass(frozen=True, slots=True)
class EnrichedWord:
    """Validated DeepSeek enrichment result for a single vocabulary word."""

    word: str
    phonetic: str
    senses: tuple[Sense, ...]
    collocations: tuple[Collocation, ...]
    example: Example
    topic: Topic
    scene: str

    def to_json(self) -> dict[str, object]:
        return {
            "word": self.word,
            "phonetic": self.phonetic,
            "senses": [sense.model_dump() for sense in self.senses],
            "collocations": [col.model_dump() for col in self.collocations],
            "example": self.example.model_dump(),
            "topic": self.topic,
            "scene": self.scene,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> EnrichedWord:
        raw_senses = data.get("senses")
        senses = tuple(
            Sense.model_validate(item)
            for item in (raw_senses if isinstance(raw_senses, list) else [])
        )
        raw_cols = data.get("collocations")
        collocations = tuple(
            Collocation.model_validate(item)
            for item in (raw_cols if isinstance(raw_cols, list) else [])
        )
        example = Example.model_validate(data.get("example"))
        topic = str(data.get("topic", ""))
        if topic not in _VALID_TOPICS:
            raise ValueError(f"invalid topic: {topic}")
        phonetic = str(data.get("phonetic", ""))
        if not is_valid_ipa(phonetic):
            raise ValueError(f"invalid phonetic: {phonetic}")
        return cls(
            word=str(data["word"]),
            phonetic=phonetic,
            senses=senses,
            collocations=collocations,
            example=example,
            topic=cast(Topic, topic),
            scene=str(data.get("scene") or topic),
        )


def prompt_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_prompt(path: Path) -> str:
    template = path.read_text(encoding="utf-8")
    if "{batch_json}" not in template:
        raise ValueError(f"prompt 缺少 {{batch_json}} 占位符: {path}")
    return template


def batch_id(words: Sequence[str]) -> str:
    digest = hashlib.sha1("\n".join(sorted(words)).encode("utf-8")).hexdigest()
    return digest[:16]


def _extract_choice_content(data: Mapping[str, object]) -> tuple[str, str]:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", ""
    first = choices[0]
    if not isinstance(first, dict):
        return "", ""
    finish_reason = str(first.get("finish_reason") or "")
    message = first.get("message")
    if not isinstance(message, dict):
        return "", finish_reason
    content = message.get("content")
    return (content if isinstance(content, str) else ""), finish_reason


class DeepSeekClient:
    def __init__(
        self,
        config: DeepSeekConfig,
        *,
        concurrency: int = LLM_CONCURRENCY,
        max_tokens: int = LLM_MAX_TOKENS,
        temperature: float = LLM_TEMPERATURE,
        timeout: float = 240.0,
    ) -> None:
        self.config = config
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self._semaphore = asyncio.Semaphore(concurrency)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> DeepSeekClient:
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def request_json(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> tuple[str, dict[str, object]]:
        if self._client is None:
            raise RuntimeError("DeepSeekClient must be used as an async context manager")
        headers = {
            "authorization": f"Bearer {self.config.api_key}",
            "content-type": "application/json",
        }
        body: dict[str, object] = {
            "model": self.config.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        async with self._semaphore:
            for attempt in range(5):
                try:
                    response = await self._client.post(
                        self.config.endpoint, headers=headers, json=body
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = exc
                else:
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = RetryableGatewayError(
                            f"DeepSeek API returned HTTP {response.status_code}"
                        )
                    elif response.status_code in (401, 403, 404):
                        raise GatewayError(
                            f"DeepSeek API returned HTTP {response.status_code}; "
                            "请检查 DEEPSEEK_BASE_URL、DEEPSEEK_API_KEY 与 DEEPSEEK_MODEL。"
                        )
                    elif response.status_code >= 400:
                        raise GatewayError(f"DeepSeek API returned HTTP {response.status_code}")
                    else:
                        try:
                            data = response.json()
                        except ValueError as exc:
                            raise PayloadError("DeepSeek response is not JSON") from exc
                        text, finish_reason = _extract_choice_content(data)
                        if finish_reason == "length":
                            raise TruncatedError("DeepSeek hit max_tokens")
                        if not text.strip():
                            last_error = PayloadError("DeepSeek returned empty content")
                        else:
                            usage = data.get("usage")
                            usage_dict = usage if isinstance(usage, dict) else {}
                            return text, usage_dict
                if attempt == 4:
                    break
                await asyncio.sleep(min(20.0, (2**attempt) + random.random()))
        raise RetryableGatewayError(str(last_error) if last_error else "DeepSeek request failed")


def _strip_json(text: str) -> str:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    start = min(
        (index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0),
        default=-1,
    )
    if start < 0:
        raise PayloadError("no JSON object/array found")
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    if end < start:
        raise PayloadError("unterminated JSON")
    return cleaned[start : end + 1]


def _extract_items(data: object) -> list[object]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "words", "data", "results"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        if "word" in data:
            return [data]
    raise PayloadError("model output has no items array")


def _clean_scene(raw: object, fallback: str) -> str:
    text = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    text = _SCENE_RE.sub("", text).strip("_")
    return text[:40] if text else fallback


def _parse_senses_field(raw: object) -> tuple[Sense, ...] | None:
    if not isinstance(raw, list) or not raw:
        return None
    grouped: dict[str, list[str]] = {}
    order: list[str] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        raw_pos = str(item.get("pos", "")).strip().lower().rstrip(".")
        pos = POS_ALIASES.get(raw_pos)
        if pos is None:
            continue
        raw_cn = item.get("cn")
        if not isinstance(raw_cn, list):
            continue
        for entry in raw_cn:
            text = to_simplified(str(entry).strip().strip(".;；,， "))
            if not text or len(text) > 32 or _ASCII_RE.search(text) or not CJK_RE.search(text):
                continue
            if pos not in grouped:
                grouped[pos] = []
                order.append(pos)
            if text not in grouped[pos] and len(grouped[pos]) < 3:
                grouped[pos].append(text)
    senses = [Sense(pos=cast(Pos, pos), cn=grouped[pos][:3]) for pos in order[:3] if grouped[pos]]
    return tuple(senses) if senses else None


def _parse_collocations_field(
    raw: object, allowed_tokens: set[str]
) -> tuple[Collocation, ...] | None:
    if not isinstance(raw, list):
        return None
    results: list[Collocation] = []
    seen_en: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        en = " ".join(str(item.get("en", "")).strip().split())
        zh = to_simplified(str(item.get("zh", "")).strip().strip("。；; "))
        if not en or not zh:
            continue
        if len(en) < 3 or len(en) > 80 or CJK_RE.search(en):
            continue
        if len(CJK_RE.findall(zh)) < 2 or len(zh) > 40:
            continue
        tokens = set(TOKEN_RE.findall(en.lower()))
        if not (tokens & allowed_tokens) or (tokens & SENSITIVE_WORDS):
            continue
        key = en.lower()
        if key in seen_en:
            continue
        seen_en.add(key)
        results.append(Collocation(en=en, zh=zh))
        if len(results) == 3:
            break
    return tuple(results) if len(results) >= 2 else None


def _parse_example_field(raw: object, allowed_tokens: set[str]) -> Example | None:
    if not isinstance(raw, dict):
        return None
    en = " ".join(str(raw.get("en", "")).strip().split())
    zh = to_simplified(str(raw.get("zh", "")).strip())
    if not en or not zh:
        return None
    if CJK_RE.search(en) or URL_RE.search(en) or EMAIL_RE.search(en):
        return None
    if not en[0].isupper() and en[0] not in "\"'":
        return None
    if en[-1] not in ".?!\"'":
        return None
    if not re.search(r"[.?!][\"']?$", en):
        return None
    words = en.split()
    if not 7 <= len(words) <= 28:
        return None
    tokens = set(TOKEN_RE.findall(en.lower()))
    if (tokens & SENSITIVE_WORDS) or not (tokens & allowed_tokens):
        return None
    if len(CJK_RE.findall(zh)) < 4 or len(zh) > 160:
        return None
    return Example(en=en, zh=zh)


def allowed_tokens_for(candidate: Candidate) -> set[str]:
    tokens = set(candidate.forms) | {candidate.word}
    if len(candidate.forms) == 0:
        tokens |= simple_forms(candidate.word)
    else:
        tokens |= simple_forms(candidate.word)
    return tokens


def parse_payload(
    text: str,
    candidates_by_word: Mapping[str, Candidate],
    requested: Sequence[str],
) -> tuple[dict[str, EnrichedWord], list[str]]:
    try:
        raw = json.loads(_strip_json(text))
    except (ValueError, PayloadError) as exc:
        raise PayloadError("model output is not valid JSON") from exc

    items = _extract_items(raw)
    requested_set = set(requested)
    results: dict[str, EnrichedWord] = {}

    for item in items:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word", "")).strip().lower()
        if word not in requested_set or word in results:
            continue
        candidate = candidates_by_word[word]
        allowed = allowed_tokens_for(candidate)

        # Keep authoritative ipa-dict/cleaned phonetic when available; otherwise validate LLM IPA.
        phonetic = candidate.phonetic
        if phonetic is None:
            phonetic = normalize_ipa(str(item.get("phonetic", "")))
        if phonetic is None or not is_valid_ipa(phonetic):
            continue

        senses = _parse_senses_field(item.get("senses"))
        if senses is None:
            continue

        collocations = _parse_collocations_field(item.get("collocations"), allowed)
        if collocations is None:
            continue

        example = _parse_example_field(item.get("example"), allowed)
        if example is None:
            continue

        raw_topic = str(item.get("topic", "")).strip().lower()
        if raw_topic not in _VALID_TOPICS:
            continue
        scene = _clean_scene(item.get("scene"), raw_topic)

        results[word] = EnrichedWord(
            word=word,
            phonetic=phonetic,
            senses=senses,
            collocations=collocations,
            example=example,
            topic=cast(Topic, raw_topic),
            scene=scene,
        )

    failures = [word for word in requested if word not in results]
    return results, failures


def _batch_json(candidates: Sequence[Candidate]) -> str:
    payload = [
        {
            "word": cand.word,
            "level": cand.level,
            "phonetic": cand.phonetic,
            "ref_senses": [{"pos": s.pos, "cn": list(s.cn)} for s in cand.senses],
        }
        for cand in candidates
    ]
    return json.dumps(payload, ensure_ascii=False)


async def _enrich_batch(
    client: DeepSeekClient,
    candidates: Sequence[Candidate],
    candidates_by_word: Mapping[str, Candidate],
    prompt_template: str,
    usage: Usage,
    *,
    single_attempts: int = 2,
) -> dict[str, EnrichedWord]:
    if not candidates:
        return {}
    words = [cand.word for cand in candidates]
    prompt = prompt_template.format(batch_json=_batch_json(candidates))
    try:
        text, usage_values = await client.request_json(prompt)
        usage.add(usage_values)
        results, failures = parse_payload(text, candidates_by_word, words)
    except (TruncatedError, PayloadError) as exc:
        if len(candidates) == 1:
            for _ in range(single_attempts - 1):
                try:
                    text, usage_values = await client.request_json(prompt)
                    usage.add(usage_values)
                    results, failures = parse_payload(text, candidates_by_word, words)
                    if not failures:
                        return results
                except (TruncatedError, PayloadError):
                    continue
            LOGGER.warning("跳过无法解析的单词: %s (%s)", words[0], exc)
            return {}
        mid = len(candidates) // 2
        left = await _enrich_batch(
            client, candidates[:mid], candidates_by_word, prompt_template, usage
        )
        right = await _enrich_batch(
            client, candidates[mid:], candidates_by_word, prompt_template, usage
        )
        return {**left, **right}

    if not failures:
        return results

    if len(candidates) == 1:
        for _ in range(single_attempts - 1):
            try:
                text, usage_values = await client.request_json(prompt)
                usage.add(usage_values)
                retry_results, retry_failures = parse_payload(text, candidates_by_word, words)
                results.update(retry_results)
                if not retry_failures:
                    return results
            except (TruncatedError, PayloadError):
                continue
        LOGGER.warning("单词精修校验失败: %s", words[0])
        return results

    failure_set = set(failures)
    subset = [cand for cand in candidates if cand.word in failure_set]
    if len(subset) == len(candidates):
        mid = len(subset) // 2
        left = await _enrich_batch(client, subset[:mid], candidates_by_word, prompt_template, usage)
        right = await _enrich_batch(
            client, subset[mid:], candidates_by_word, prompt_template, usage
        )
        results.update(left)
        results.update(right)
        return results

    retry_part = await _enrich_batch(client, subset, candidates_by_word, prompt_template, usage)
    results.update(retry_part)
    return results


def _read_enriched_file(path: Path) -> dict[str, EnrichedWord]:
    if not path.exists():
        return {}
    mapping: dict[str, EnrichedWord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = EnrichedWord.from_json(json.loads(line))
            mapping[item.word] = item
    return mapping


def _write_enriched_file(path: Path, items: Mapping[str, EnrichedWord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for word in sorted(items):
            handle.write(json.dumps(items[word].to_json(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_enriched_words(out_dir: Path) -> dict[str, EnrichedWord]:
    mapping: dict[str, EnrichedWord] = {}
    if not out_dir.exists():
        return mapping
    for path in sorted(out_dir.glob("*.jsonl")):
        for word, item in _read_enriched_file(path).items():
            mapping.setdefault(word, item)
    return mapping


async def enrich_candidates(
    candidates: Sequence[Candidate],
    prompt_template: str,
    out_dir: Path,
    *,
    concurrency: int = LLM_CONCURRENCY,
    batch_size: int = LLM_BATCH_SIZE,
    limit: int | None = None,
) -> tuple[dict[str, EnrichedWord], list[str], Usage]:
    selected = list(candidates[:limit]) if limit else list(candidates)
    if not selected:
        return {}, [], Usage()

    candidates_by_word = {cand.word: cand for cand in selected}
    batches = [
        selected[index : index + batch_size] for index in range(0, len(selected), batch_size)
    ]
    usage = Usage()
    results: dict[str, EnrichedWord] = {}
    known = load_enriched_words(out_dir)
    batch_semaphore = asyncio.Semaphore(concurrency)
    counter = {"done": 0}
    counter_lock = asyncio.Lock()

    config = DeepSeekConfig.from_env()
    async with DeepSeekClient(config, concurrency=concurrency) as client:

        async def process(batch: Sequence[Candidate]) -> dict[str, EnrichedWord]:
            path = out_dir / f"{batch_id([cand.word for cand in batch])}.jsonl"
            existing = {cand.word: known[cand.word] for cand in batch if cand.word in known}
            missing = [cand for cand in batch if cand.word not in known]
            if missing:
                try:
                    generated = await _enrich_batch(
                        client, missing, candidates_by_word, prompt_template, usage
                    )
                except RetryableGatewayError as exc:
                    LOGGER.warning("批次 %s 重试耗尽，跳过待后续续跑: %s", path.stem, exc)
                    generated = {}
                existing.update(generated)
                known.update(generated)
                if existing:
                    _write_enriched_file(path, existing)
            async with counter_lock:
                counter["done"] += 1
                if counter["done"] % 10 == 0 or counter["done"] == len(batches):
                    LOGGER.info(
                        "DeepSeek 批次 %s/%s 完成（累计请求 %s，输入 %s / 输出 %s tokens）",
                        counter["done"],
                        len(batches),
                        usage.requests,
                        usage.input_tokens,
                        usage.output_tokens,
                    )
            return existing

        async def guarded(batch: Sequence[Candidate]) -> dict[str, EnrichedWord]:
            async with batch_semaphore:
                return await process(batch)

        gathered = await asyncio.gather(*(guarded(batch) for batch in batches))
        for mapping in gathered:
            results.update(mapping)

    failures = [cand.word for cand in selected if cand.word not in results]
    return results, failures, usage
