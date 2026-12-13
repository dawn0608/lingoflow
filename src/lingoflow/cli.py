"""Command-line entry points for the 8,000-word learning vocabulary pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from .config import (
    CHECKSUMS_PATH,
    DEEPSEEK_MODEL,
    ECDICT_PATH,
    ENRICHED_DIR,
    FINAL_META_PATH,
    FINAL_WORDS_PATH,
    IPA_DICT_PATH,
    LLM_BATCH_SIZE,
    LLM_CONCURRENCY,
    LLM_USAGE_PATH,
    MODERN_WORDS_PATH,
    PROMPT_PATH,
    RESERVE_PATH,
    SELECTED_PATH,
    SELECTION_STATS_PATH,
    TRAVEL_WORDS_PATH,
)
from .ecdict import download_ecdict, download_ipa_dict, iter_records, sha256_file
from .ipa import load_ipa_dict
from .llm import (
    GatewayError,
    enrich_candidates,
    load_enriched_words,
    load_prompt,
    prompt_sha256,
)
from .pipeline import (
    BuildError,
    build_dataset,
    default_source_paths,
    write_final_dataset,
    write_meta,
)
from .selection import (
    build_candidates,
    load_modern_words,
    load_travel_words,
    read_candidates,
    select_candidates,
    write_candidates,
)
from .validate import validate_dataset

LOGGER = logging.getLogger("lingoflow")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json_dict(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _write_checksums() -> None:
    lines: list[str] = []
    for path in sorted(default_source_paths()):
        if path.exists():
            lines.append(f"{sha256_file(path)}  {path.name}")
    CHECKSUMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKSUMS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_download(_args: argparse.Namespace) -> int:
    LOGGER.info("下载 ECDICT: %s", ECDICT_PATH)
    download_ecdict()
    LOGGER.info("下载标准美式 IPA 词典 (ipa-dict en_US): %s", IPA_DICT_PATH)
    download_ipa_dict()
    _write_checksums()
    for path in default_source_paths():
        size = path.stat().st_size / (1024 * 1024) if path.exists() else 0
        LOGGER.info("%s: %.1f MB", path.name, size)
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    ipa_map = load_ipa_dict(Path(args.ipa_dict))
    travel_words = load_travel_words(Path(args.travel_words))
    modern_words = load_modern_words(Path(args.modern_words))
    LOGGER.info(
        "解析 ECDICT 并筛选高质量词表（IPA=%s 词，旅行词=%s，现代实用词=%s）",
        len(ipa_map),
        len(travel_words),
        len(modern_words),
    )
    candidates = build_candidates(
        iter_records(Path(args.ecdict)),
        ipa_map,
        travel_words,
        modern_words,
    )
    LOGGER.info("高质量候选词池: %s", len(candidates))
    selected, reserve, stats = select_candidates(
        candidates,
        target=args.target,
        reserve_size=args.reserve,
    )
    write_candidates(Path(args.out_selected), selected)
    write_candidates(Path(args.out_reserve), reserve)
    _write_json(Path(args.out_stats), stats)
    LOGGER.info(
        "选中 %s 词，reserve %s 词；level=%s；tag=%s",
        len(selected),
        len(reserve),
        stats["level_counts"],
        stats["tag_counts"],
    )
    if stats["shortfall"]:
        LOGGER.warning("候选不足，缺口 %s 个", stats["shortfall"])
    return 0


def cmd_enrich(args: argparse.Namespace) -> int:
    selected = read_candidates(Path(args.selected))
    reserve = read_candidates(Path(args.reserve))
    candidates = selected + reserve
    start = max(0, args.offset)
    end = start + args.limit if args.limit else None
    subset = candidates[start:end]
    LOGGER.info(
        "DeepSeek 批量精修待处理 %s 词（offset=%s, batch=%s, concurrency=%s）",
        len(subset),
        start,
        args.batch_size,
        args.concurrency,
    )
    prompt_path = Path(args.prompt)
    prompt_template = load_prompt(prompt_path)
    prompt_hash = prompt_sha256(prompt_path)
    enriched, failures, usage = asyncio.run(
        enrich_candidates(
            subset,
            prompt_template,
            Path(args.enriched_dir),
            concurrency=args.concurrency,
            batch_size=args.batch_size,
        )
    )

    usage_payload = usage.to_dict()
    previous = _read_json_dict(Path(args.usage))
    previous_failures: list[str] = []
    if previous:
        prev_usage = previous.get("usage")
        if isinstance(prev_usage, dict):
            for key in ("input_tokens", "output_tokens", "cache_hit_tokens", "requests"):
                val = prev_usage.get(key)
                if isinstance(val, int):
                    usage_payload[key] += val
        raw_failures = previous.get("failures")
        if isinstance(raw_failures, list):
            previous_failures = [str(item) for item in raw_failures if str(item) not in enriched]

    _write_json(
        Path(args.usage),
        {
            "usage": usage_payload,
            "failures": sorted(set(previous_failures) | set(failures)),
            "prompt_sha256": prompt_hash,
            "model": os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_MODEL),
        },
    )
    LOGGER.info(
        "完成精修 %s 词，失败 %s 词；本次 token 用量 %s",
        len(enriched),
        len(failures),
        usage.to_dict(),
    )
    if failures:
        LOGGER.warning("失败单词（前 20 个）: %s", failures[:20])
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    selected = read_candidates(Path(args.selected))
    reserve = read_candidates(Path(args.reserve))
    enriched = load_enriched_words(Path(args.enriched_dir))
    LOGGER.info(
        "构建最终词库: selected=%s reserve=%s enriched=%s",
        len(selected),
        len(reserve),
        len(enriched),
    )
    result = build_dataset(
        selected,
        reserve,
        enriched,
        expect=args.expect,
    )
    out_path = Path(args.out)
    write_final_dataset(out_path, result.entries)
    usage_data = _read_json_dict(Path(args.usage))
    model_name = (
        str(usage_data["model"])
        if usage_data and isinstance(usage_data.get("model"), str)
        else os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_MODEL)
    )
    write_meta(
        Path(args.meta),
        entries=result.entries,
        build_stats=result.stats,
        schedule_stats=result.schedule_stats,
        selection_stats=_read_json_dict(Path(args.selection_stats)),
        llm_usage=usage_data,
        model=model_name,
        prompt_hash=prompt_sha256(Path(args.prompt)) if Path(args.prompt).exists() else None,
        source_paths=default_source_paths(),
    )
    LOGGER.info("写出 %s 条到 %s", len(result.entries), out_path)
    LOGGER.info("编排统计: %s", result.schedule_stats)

    report = validate_dataset(out_path, expect=args.expect)
    for warning in report.warnings:
        LOGGER.warning(warning)
    if not report.ok:
        for error in report.errors[:20]:
            LOGGER.error(error)
        return 1
    LOGGER.info("校验通过: %s", report.stats)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report = validate_dataset(Path(args.path), expect=args.expect)
    for warning in report.warnings:
        LOGGER.warning(warning)
    for error in report.errors:
        LOGGER.error(error)
    if report.ok:
        LOGGER.info("校验通过: %s", report.stats)
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lingoflow",
        description="构建 8,000 词（1,000 天 × 每日 8 词）精品英语学习词库",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="下载 ECDICT 与标准美式 IPA 词典")
    download.set_defaults(func=cmd_download)

    select = subparsers.add_parser("select", help="筛选 8,000 词并做 5 级难度分级")
    select.add_argument("--ecdict", default=str(ECDICT_PATH))
    select.add_argument("--ipa-dict", default=str(IPA_DICT_PATH))
    select.add_argument("--travel-words", default=str(TRAVEL_WORDS_PATH))
    select.add_argument("--modern-words", default=str(MODERN_WORDS_PATH))
    select.add_argument("--target", type=int, default=8000)
    select.add_argument("--reserve", type=int, default=300)
    select.add_argument("--out-selected", default=str(SELECTED_PATH))
    select.add_argument("--out-reserve", default=str(RESERVE_PATH))
    select.add_argument("--out-stats", default=str(SELECTION_STATS_PATH))
    select.set_defaults(func=cmd_select)

    enrich = subparsers.add_parser("enrich", help="使用 DeepSeek 批量精修释义/搭配/例句/主题")
    enrich.add_argument("--selected", default=str(SELECTED_PATH))
    enrich.add_argument("--reserve", default=str(RESERVE_PATH))
    enrich.add_argument("--enriched-dir", default=str(ENRICHED_DIR))
    enrich.add_argument("--prompt", default=str(PROMPT_PATH))
    enrich.add_argument("--usage", default=str(LLM_USAGE_PATH))
    enrich.add_argument("--concurrency", type=int, default=LLM_CONCURRENCY)
    enrich.add_argument("--batch-size", type=int, default=LLM_BATCH_SIZE)
    enrich.add_argument("--limit", type=int, default=None)
    enrich.add_argument("--offset", type=int, default=0)
    enrich.set_defaults(func=cmd_enrich)

    build = subparsers.add_parser("build", help="合并精修词条、执行千天编排并写出最终 JSONL")
    build.add_argument("--selected", default=str(SELECTED_PATH))
    build.add_argument("--reserve", default=str(RESERVE_PATH))
    build.add_argument("--enriched-dir", default=str(ENRICHED_DIR))
    build.add_argument("--out", default=str(FINAL_WORDS_PATH))
    build.add_argument("--meta", default=str(FINAL_META_PATH))
    build.add_argument("--selection-stats", default=str(SELECTION_STATS_PATH))
    build.add_argument("--usage", default=str(LLM_USAGE_PATH))
    build.add_argument("--prompt", default=str(PROMPT_PATH))
    build.add_argument("--expect", type=int, default=8000)
    build.set_defaults(func=cmd_build)

    validate = subparsers.add_parser("validate", help="校验最终 JSONL 词库")
    validate.add_argument("path", nargs="?", default=str(FINAL_WORDS_PATH))
    validate.add_argument("--expect", type=int, default=8000)
    validate.set_defaults(func=cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        return int(args.func(args))
    except (GatewayError, BuildError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
