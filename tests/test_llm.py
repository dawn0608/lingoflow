from __future__ import annotations

import json

import httpx
import pytest
import respx

from lingoflow.llm import (
    GatewayClient,
    GatewayConfig,
    TruncatedError,
    Usage,
    _extract_text,
    batch_id,
    parse_payload,
)
from lingoflow.selection import Candidate
from lingoflow.senses import Sense

FORMS = {"abandon": {"abandon", "abandoned"}}


def make_candidate() -> Candidate:
    return Candidate(
        word="abandon",
        phonetic="/əˈbændən/",
        senses=(Sense(pos="v.", cn=("放弃",)),),
        tags=frozenset({"cet4"}),
        freq_rank=100,
        collins=5,
        oxford=1,
        forms=frozenset({"abandon", "abandoned"}),
    )


def test_parse_payload_valid() -> None:
    text = json.dumps(
        [
            {
                "word": "abandon",
                "en": "They had to abandon the car and walk home.",
                "zh": "他们不得不弃车步行回家。",
            }
        ],
        ensure_ascii=False,
    )
    results, failures = parse_payload(text, ["abandon"], FORMS)
    assert failures == []
    assert results["abandon"].source == "deepseek"
    assert results["abandon"].en.startswith("They had to")


def test_parse_payload_rejects_missing_target_word() -> None:
    text = json.dumps(
        [
            {
                "word": "abandon",
                "en": "They had to leave the car and walk home.",
                "zh": "他们不得不弃车步行回家。",
            }
        ],
        ensure_ascii=False,
    )
    results, failures = parse_payload(text, ["abandon"], FORMS)
    assert results == {}
    assert failures == ["abandon"]


def test_parse_payload_accepts_markdown_fence_and_ignores_extra_items() -> None:
    items = [
        {
            "word": "abandon",
            "en": "They had to abandon the car and walk home.",
            "zh": "他们不得不弃车步行回家。",
        },
        {
            "word": "unknown",
            "en": "They had to abandon the car and walk home.",
            "zh": "他们不得不弃车步行回家。",
        },
    ]
    text = "```json\n" + json.dumps(items, ensure_ascii=False) + "\n```"
    results, failures = parse_payload(text, ["abandon"], FORMS)
    assert failures == []
    assert set(results) == {"abandon"}


def test_extract_text_ignores_thinking_blocks() -> None:
    data = {
        "content": [
            {"type": "thinking", "thinking": "I should output []"},
            {"type": "text", "text": "[]"},
        ]
    }
    assert _extract_text(data) == "[]"


def test_batch_id_is_order_independent() -> None:
    assert batch_id(["alpha", "beta"]) == batch_id(["beta", "alpha"])


def test_usage_accepts_string_numbers() -> None:
    usage = Usage()
    usage.add({"input_tokens": "5", "output_tokens": 2})
    assert usage.to_dict() == {"input_tokens": 5, "output_tokens": 2, "requests": 1}


def test_gateway_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token")
    monkeypatch.setenv("ANTHROPIC_MODEL", "model")
    config = GatewayConfig.from_env()
    assert config.endpoint == "https://gateway.test/v1/messages"


@pytest.mark.asyncio
async def test_gateway_request_uses_text_blocks_only() -> None:
    config = GatewayConfig(
        base_url="https://gateway.test",
        token="token",
        model="model",
        endpoint="https://gateway.test/v1/messages",
    )
    with respx.mock:
        route = respx.post(config.endpoint).mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "secret thoughts"},
                        {"type": "text", "text": "[]"},
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                },
            )
        )
        async with GatewayClient(config, concurrency=1) as client:
            text, usage = await client.request("hello")
    assert route.called
    assert text == "[]"
    assert usage == {"input_tokens": 3, "output_tokens": 4}


@pytest.mark.asyncio
async def test_gateway_truncation_raises() -> None:
    config = GatewayConfig(
        base_url="https://gateway.test",
        token="token",
        model="model",
        endpoint="https://gateway.test/v1/messages",
    )
    with respx.mock:
        respx.post(config.endpoint).mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "partial"}],
                    "stop_reason": "max_tokens",
                    "usage": {},
                },
            )
        )
        async with GatewayClient(config, concurrency=1) as client:
            with pytest.raises(TruncatedError):
                await client.request("hello")


def test_candidate_placeholder_is_used() -> None:
    # Keeps the Candidate import meaningful for readers of this test module.
    assert make_candidate().word == "abandon"
