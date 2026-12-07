"""DeepSeek (Anthropic-compatible gateway) example generation."""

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

import httpx

from .config import (
    ANTHROPIC_VERSION,
    CJK_RE,
    EMAIL_RE,
    LLM_BATCH_SIZE,
    LLM_CONCURRENCY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    SENSITIVE_WORDS,
    TOKEN_RE,
    URL_RE,
)
from .schema import Example
from .selection import Candidate
from .senses import to_simplified
from .tatoeba import simple_forms

LOGGER = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


class GatewayError(RuntimeError):
    """Non-retryable gateway failure (bad credentials, missing endpoint, ...)."""


class RetryableGatewayError(RuntimeError):
    """Gateway kept returning 429/5xx after retries."""


class TruncatedError(RuntimeError):
    """The model hit max_tokens before completing its answer."""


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
    requests: int = 0

    def add(self, values: dict[str, object] | None) -> None:
        if not values:
            return
        self.input_tokens += _as_int(values.get("input_tokens"))
        self.output_tokens += _as_int(values.get("output_tokens"))
        self.requests += 1

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "requests": self.requests,
        }


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    base_url: str
    token: str
    model: str
    endpoint: str

    @classmethod
    def from_env(cls) -> GatewayConfig:
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip().rstrip("/")
        token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
        model = os.environ.get("ANTHROPIC_MODEL", "").strip()
        if not base_url or not token or not model:
            raise GatewayError(
                "缺少 ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL；"
                "请在 Claude Code 环境中运行，或通过环境变量注入。"
            )
        endpoint = f"{base_url}/messages" if base_url.endswith("/v1") else f"{base_url}/v1/messages"
        return cls(base_url=base_url, token=token, model=model, endpoint=endpoint)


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


def _extract_text(data: Mapping[str, object]) -> str:
    content = data.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        if chunks:
            return "".join(chunks)
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content
    return ""


class GatewayClient:
    def __init__(
        self,
        config: GatewayConfig,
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

    async def __aenter__(self) -> GatewayClient:
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def request(
        self, prompt: str, *, max_tokens: int | None = None
    ) -> tuple[str, dict[str, object]]:
        if self._client is None:
            raise RuntimeError("GatewayClient must be used as an async context manager")
        headers = {
            "authorization": f"Bearer {self.config.token}",
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        body: dict[str, object] = {
            "model": self.config.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        last_error: Exception | None = None
        async with self._semaphore:
            for attempt in range(4):
                try:
                    response = await self._client.post(
                        self.config.endpoint, headers=headers, json=body
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = exc
                else:
                    if response.status_code in (429, 500, 502, 503, 504):
                        last_error = RetryableGatewayError(
                            f"gateway returned HTTP {response.status_code}"
                        )
                    elif response.status_code in (401, 403, 404):
                        raise GatewayError(
                            f"gateway returned HTTP {response.status_code}; "
                            "请检查 base URL、Bearer token 与模型名。"
                        )
                    elif response.status_code >= 400:
                        raise GatewayError(f"gateway returned HTTP {response.status_code}")
                    else:
                        try:
                            data = response.json()
                        except ValueError as exc:
                            raise PayloadError("gateway response is not JSON") from exc
                        text = _extract_text(data)
                        if not text:
                            raise PayloadError("gateway response has no text block")
                        if data.get("stop_reason") == "max_tokens":
                            raise TruncatedError("model hit max_tokens")
                        usage = data.get("usage")
                        usage_dict = usage if isinstance(usage, dict) else {}
                        return text, usage_dict
                if attempt == 3:
                    break
                await asyncio.sleep((2**attempt) + random.random())
        raise RetryableGatewayError(str(last_error) if last_error else "gateway request failed")


def _strip_json(text: str) -> str:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    start = min(
        (index for index in (cleaned.find("["), cleaned.find("{")) if index >= 0),
        default=-1,
    )
    if start < 0:
        raise PayloadError("no JSON array/object found")
    end_array = cleaned.rfind("]")
    end_object = cleaned.rfind("}")
    end = max(end_array, end_object)
    if end < start:
        raise PayloadError("unterminated JSON")
    return cleaned[start : end + 1]


def _as_list(data: object) -> list[object]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("examples", "items", "data", "results"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        return [data]
    raise PayloadError("model output is not a JSON array")


def _valid_generated(word: str, en: str, zh: str, forms: set[str]) -> bool:
    if not en or not zh:
        return False
    if CJK_RE.search(en) or URL_RE.search(en) or EMAIL_RE.search(en):
        return False
    if not en[0].isupper() and en[0] not in "\"'":
        return False
    if en[-1] not in ".?!":
        return False
    words = en.split()
    if not 5 <= len(words) <= 30:
        return False
    tokens = set(TOKEN_RE.findall(en.lower()))
    if tokens & SENSITIVE_WORDS:
        return False
    if not tokens & forms:
        return False
    if len(CJK_RE.findall(zh)) < 2:
        return False
    return len(zh) <= 200


def parse_payload(
    text: str,
    requested: Sequence[str],
    forms_by_word: dict[str, set[str]],
) -> tuple[dict[str, Example], list[str]]:
    try:
        raw = json.loads(_strip_json(text))
    except (ValueError, PayloadError) as exc:
        raise PayloadError("model output is not valid JSON") from exc
    items = _as_list(raw)
    requested_set = set(requested)
    results: dict[str, Example] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word", "")).strip().lower()
        en = str(item.get("en", "")).strip()
        zh = to_simplified(str(item.get("zh", "")).strip())
        if word not in requested_set or word in results:
            continue
        if not _valid_generated(word, en, zh, forms_by_word.get(word, {word})):
            continue
        results[word] = Example(en=en, zh=zh, source="deepseek")
    failures = [word for word in requested if word not in results]
    return results, failures


def _batch_json(candidates: Sequence[Candidate]) -> str:
    payload = [
        {
            "word": candidate.word,
            "phonetic": candidate.phonetic,
            "senses": [{"pos": sense.pos, "cn": list(sense.cn)} for sense in candidate.senses],
        }
        for candidate in candidates
    ]
    return json.dumps(payload, ensure_ascii=False)


def _build_forms(candidates: Sequence[Candidate]) -> dict[str, set[str]]:
    forms_by_word: dict[str, set[str]] = {}
    for candidate in candidates:
        forms = set(candidate.forms)
        if len(forms) <= 1:
            forms |= simple_forms(candidate.word)
        forms.add(candidate.word)
        forms_by_word[candidate.word] = forms
    return forms_by_word


async def _generate_words(
    client: GatewayClient,
    candidates: Sequence[Candidate],
    prompt_template: str,
    forms_by_word: dict[str, set[str]],
    usage: Usage,
    *,
    single_attempts: int = 2,
) -> dict[str, Example]:
    if not candidates:
        return {}
    words = [candidate.word for candidate in candidates]
    prompt = prompt_template.format(batch_json=_batch_json(candidates))
    try:
        text, usage_values = await client.request(prompt)
        usage.add(usage_values)
        results, failures = parse_payload(text, words, forms_by_word)
    except (TruncatedError, PayloadError) as exc:
        if len(candidates) == 1:
            for _ in range(single_attempts - 1):
                try:
                    text, usage_values = await client.request(prompt)
                    usage.add(usage_values)
                    results, failures = parse_payload(text, words, forms_by_word)
                    if not failures:
                        return results
                except (TruncatedError, PayloadError):
                    continue
            LOGGER.warning("跳过无法解析的单词: %s (%s)", words[0], exc)
            return {}
        midpoint = len(candidates) // 2
        left = await _generate_words(
            client, candidates[:midpoint], prompt_template, forms_by_word, usage
        )
        right = await _generate_words(
            client, candidates[midpoint:], prompt_template, forms_by_word, usage
        )
        return {**left, **right}

    if not failures:
        return results

    if len(candidates) == 1:
        for _ in range(single_attempts - 1):
            text, usage_values = await client.request(prompt)
            usage.add(usage_values)
            retry_results, retry_failures = parse_payload(text, words, forms_by_word)
            results.update(retry_results)
            if not retry_failures:
                return results
        LOGGER.warning("单词例句校验失败: %s", words[0])
        return results

    failure_set = set(failures)
    subset = [candidate for candidate in candidates if candidate.word in failure_set]
    midpoint = len(subset) // 2
    left = await _generate_words(client, subset[:midpoint], prompt_template, forms_by_word, usage)
    right = await _generate_words(client, subset[midpoint:], prompt_template, forms_by_word, usage)
    results.update(left)
    results.update(right)
    return results


def _read_example_map(path: Path) -> dict[str, Example]:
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


def _write_example_map(path: Path, examples: dict[str, Example]) -> None:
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


async def generate_examples(
    candidates: Sequence[Candidate],
    prompt_template: str,
    out_dir: Path,
    *,
    concurrency: int = LLM_CONCURRENCY,
    batch_size: int = LLM_BATCH_SIZE,
    limit: int | None = None,
) -> tuple[dict[str, Example], list[str], Usage]:
    selected = list(candidates[:limit]) if limit else list(candidates)
    if not selected:
        return {}, [], Usage()

    forms_by_word = _build_forms(selected)
    batches = [
        selected[index : index + batch_size] for index in range(0, len(selected), batch_size)
    ]
    usage = Usage()
    results: dict[str, Example] = {}
    known = load_generated_examples(out_dir)
    batch_semaphore = asyncio.Semaphore(concurrency)
    counter = {"done": 0}
    counter_lock = asyncio.Lock()

    config = GatewayConfig.from_env()
    async with GatewayClient(config, concurrency=concurrency) as client:

        async def process(batch: Sequence[Candidate]) -> dict[str, Example]:
            path = out_dir / f"{batch_id([candidate.word for candidate in batch])}.jsonl"
            existing = {
                candidate.word: known[candidate.word]
                for candidate in batch
                if candidate.word in known
            }
            missing = [candidate for candidate in batch if candidate.word not in known]
            if missing:
                generated = await _generate_words(
                    client, missing, prompt_template, forms_by_word, usage
                )
                existing.update(generated)
                known.update(generated)
                _write_example_map(path, existing)
            async with counter_lock:
                counter["done"] += 1
                if counter["done"] % 10 == 0 or counter["done"] == len(batches):
                    LOGGER.info(
                        "LLM 批次 %s/%s 完成",
                        counter["done"],
                        len(batches),
                    )
            return existing

        async def guarded(batch: Sequence[Candidate]) -> dict[str, Example]:
            async with batch_semaphore:
                return await process(batch)

        gathered = await asyncio.gather(*(guarded(batch) for batch in batches))
        for mapping in gathered:
            results.update(mapping)

    failures = [candidate.word for candidate in selected if candidate.word not in results]
    return results, failures, usage


def load_generated_examples(out_dir: Path) -> dict[str, Example]:
    examples: dict[str, Example] = {}
    if not out_dir.exists():
        return examples
    for path in sorted(out_dir.glob("*.jsonl")):
        for word, example in _read_example_map(path).items():
            examples.setdefault(word, example)
    return examples
