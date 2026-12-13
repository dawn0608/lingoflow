from __future__ import annotations

import json

import httpx
import pytest
import respx

from lingoflow.llm import (
    DeepSeekClient,
    DeepSeekConfig,
    TruncatedError,
    Usage,
    batch_id,
    parse_payload,
)
from lingoflow.selection import Candidate
from lingoflow.senses import Sense


def make_candidate(word: str = "abandon", *, phonetic: str | None = "/əˈbændən/") -> Candidate:
    return Candidate(
        word=word,
        phonetic=phonetic,
        senses=(Sense(pos="v.", cn=("放弃",)),),
        tags=frozenset({"cet4", "oxford"}),
        raw_tags=frozenset({"cet4"}),
        rank=1800,
        level=2,
        collins=4,
        oxford=1,
        forms=frozenset({"abandoned", "abandoning", "abandons"}),
    )


def _valid_item_dict(word: str = "abandon") -> dict[str, object]:
    return {
        "word": word,
        "phonetic": "/əˈbændən/",
        "senses": [
            {"pos": "vt.", "cn": ["放弃", "抛弃"]},
            {"pos": "n.", "cn": ["放任"]},
        ],
        "collocations": [
            {"en": "abandon a plan", "zh": "放弃计划"},
            {"en": "abandon hope", "zh": "放弃希望"},
        ],
        "example": {
            "en": "Heavy snow forced us to abandon our hiking plan early.",
            "zh": "大雪迫使我们提前放弃了徒步计划。",
        },
        "topic": "action",
        "scene": "give_up",
    }


def test_parse_payload_valid_and_normalizes_pos() -> None:
    cand = make_candidate()
    text = json.dumps({"items": [_valid_item_dict()]}, ensure_ascii=False)
    results, failures = parse_payload(text, {"abandon": cand}, ["abandon"])
    assert failures == []
    enriched = results["abandon"]
    assert enriched.senses[0].pos == "v."
    assert enriched.topic == "action"
    assert len(enriched.collocations) == 2


def test_parse_payload_keeps_authoritative_candidate_ipa() -> None:
    cand = make_candidate(phonetic="/əˈbændən/")
    item = _valid_item_dict()
    item["phonetic"] = "/ˈwrong/"
    text = json.dumps({"items": [item]}, ensure_ascii=False)
    results, failures = parse_payload(text, {"abandon": cand}, ["abandon"])
    assert failures == []
    assert results["abandon"].phonetic == "/əˈbændən/"


def test_parse_payload_fills_missing_candidate_ipa_from_llm() -> None:
    cand = make_candidate("website", phonetic=None)
    cand.forms = frozenset({"websites"})
    item = {
        "word": "website",
        "phonetic": "/ˈwɛbˌsaɪt/",
        "senses": [{"pos": "n.", "cn": ["网站"]}],
        "collocations": [
            {"en": "official website", "zh": "官方网站"},
            {"en": "visit a website", "zh": "访问网站"},
        ],
        "example": {
            "en": "You can check the latest ticket prices on our official website.",
            "zh": "你可以在我们的官方网站上查看最新票价。",
        },
        "topic": "tech",
        "scene": "web_browsing",
    }
    text = json.dumps({"items": [item]}, ensure_ascii=False)
    results, failures = parse_payload(text, {"website": cand}, ["website"])
    assert failures == []
    assert results["website"].phonetic == "/ˈwɛbˌsaɪt/"


def test_parse_payload_rejects_missing_word_or_bad_topic() -> None:
    cand = make_candidate()
    bad_example = _valid_item_dict()
    bad_example["example"] = {
        "en": "Heavy snow forced us to leave the cabin early.",
        "zh": "大雪迫使我们提前离开木屋。",
    }
    results, failures = parse_payload(
        json.dumps({"items": [bad_example]}, ensure_ascii=False),
        {"abandon": cand},
        ["abandon"],
    )
    assert results == {}
    assert failures == ["abandon"]

    bad_topic = _valid_item_dict()
    bad_topic["topic"] = "not_a_valid_topic"
    results2, failures2 = parse_payload(
        json.dumps({"items": [bad_topic]}, ensure_ascii=False),
        {"abandon": cand},
        ["abandon"],
    )
    assert results2 == {}
    assert failures2 == ["abandon"]


def test_batch_id_is_order_independent() -> None:
    assert batch_id(["alpha", "beta"]) == batch_id(["beta", "alpha"])


def test_usage_tracks_cache_hits() -> None:
    usage = Usage()
    usage.add({"prompt_tokens": 100, "completion_tokens": 50, "prompt_cache_hit_tokens": 60})
    assert usage.to_dict() == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_hit_tokens": 60,
        "requests": 1,
    }


def test_deepseek_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    config = DeepSeekConfig.from_env()
    assert config.endpoint == "https://api.deepseek.com/chat/completions"
    assert config.model == "deepseek-chat"


@pytest.mark.asyncio
async def test_deepseek_client_request_json() -> None:
    config = DeepSeekConfig(
        base_url="https://api.deepseek.test",
        api_key="test-key",
        model="deepseek-chat",
        endpoint="https://api.deepseek.test/chat/completions",
    )
    with respx.mock:
        route = respx.post(config.endpoint).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"items": []}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        )
        async with DeepSeekClient(config, concurrency=1) as client:
            text, usage = await client.request_json("return json")
    assert route.called
    assert text == '{"items": []}'
    assert usage == {"prompt_tokens": 10, "completion_tokens": 5}


@pytest.mark.asyncio
async def test_deepseek_client_truncation_raises() -> None:
    config = DeepSeekConfig(
        base_url="https://api.deepseek.test",
        api_key="test-key",
        model="deepseek-chat",
        endpoint="https://api.deepseek.test/chat/completions",
    )
    with respx.mock:
        respx.post(config.endpoint).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"items": ['},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {},
                },
            )
        )
        async with DeepSeekClient(config, concurrency=1) as client:
            with pytest.raises(TruncatedError):
                await client.request_json("return json")
