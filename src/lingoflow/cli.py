"""Command-line entry points for the vocabulary dataset pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .config import (
    CHECKSUMS_PATH,
    ECDICT_PATH,
    FINAL_META_PATH,
    FINAL_WORDS_PATH,
    GENERATED_DIR,
    LLM_BATCH_SIZE,
    LLM_CONCURRENCY,
    PROMPT_PATH,
    RESERVE_PATH,
    SELECTED_PATH,
    SELECTION_STATS_PATH,
    TATOEBA_CMN_SENTENCES,
    TATOEBA_ENG_SENTENCES,
    TATOEBA_EXAMPLES_PATH,
    TATOEBA_LINKS,
    TATOEBA_STATS_PATH,
    TRAVEL_WORDS_PATH,
    WORK_DIR,
)
from .ecdict import download_ecdict, iter_records, sha256_file
from .examples import run_generation
from .llm import GatewayError, load_generated_examples, prompt_sha256
from .pipeline import (
    BuildError,
    build_dataset,
    default_source_paths,
    write_final_dataset,
    write_meta,
)
from .selection import (
    build_candidates,
    load_travel_words,
    read_candidates,
    select_candidates,
    write_candidates,
)
from .tatoeba import (
    build_form_map,
    download_tatoeba,
    load_chinese_sentences,
    load_links,
    match_examples,
    read_examples,
    scan_english_sentences,
    write_examples,
)
from .validate import validate_dataset

LOGGER = logging.getLogger("lingoflow")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> object | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_dict(path: Path) -> dict[str, object] | None:
    data = _read_json(path)
    return data if isinstance(data, dict) else None


def _write_checksums() -> None:
    lines: list[str] = []
    for path in sorted([ECDICT_PATH, *default_source_paths()[1:]]):
        if path.exists():
            lines.append(f"{sha256_file(path)}  {path.name}")
    CHECKSUMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKSUMS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_download(args: argparse.Namespace) -> int:
    LOGGER.info("下载 ECDICT: %s", ECDICT_PATH)
    download_ecdict()
    LOGGER.info("下载 Tatoeba en-zh 文件")
    download_tatoeba()
    _write_checksums()
    for path in [ECDICT_PATH, TATOEBA_CMN_SENTENCES, TATOEBA_LINKS, TATOEBA_ENG_SENTENCES]:
        size = path.stat().st_size / (1024 * 1024) if path.exists() else 0
        LOGGER.info("%s: %.1f MB", path.name, size)
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    travel_words = load_travel_words(Path(args.travel_words))
    LOGGER.info("解析 ECDICT 并筛选词表（旅行/生活补充词 %s 个）", len(travel_words))
    candidates = build_candidates(iter_records(Path(args.ecdict)), travel_words)
    LOGGER.info("合格候选词: %s", len(candidates))
    selected, reserve, stats = select_candidates(
        candidates,
        target=args.target,
        reserve_size=args.reserve,
        travel_cap=args.travel_cap,
    )
    write_candidates(Path(args.out_selected), selected)
    write_candidates(Path(args.out_reserve), reserve)
    _write_json(Path(args.out_stats), stats)
    LOGGER.info(
        "选中 %s 个，reserve %s 个；tag=%s",
        len(selected),
        len(reserve),
        stats["tag_counts"],
    )
    if stats["shortfall"]:
        LOGGER.warning("候选不足，缺口 %s 个", stats["shortfall"])
    minimums = stats.get("minimums_met")
    if isinstance(minimums, dict) and not all(minimums.values()):
        LOGGER.warning("部分 tag 未达到建议覆盖量: %s", minimums)
    return 0


def cmd_tatoeba(args: argparse.Namespace) -> int:
    selected = read_candidates(Path(args.selected))
    reserve = read_candidates(Path(args.reserve))
    candidates = selected + reserve
    LOGGER.info("加载 Tatoeba 中文句与链接")
    cmn_sentences = load_chinese_sentences(Path(args.cmn_sentences))
    links = load_links(cmn_sentences, Path(args.links))
    LOGGER.info("中文句 %s 条，英文链接 %s 条", len(cmn_sentences), len(links))
    LOGGER.info("扫描英文句并匹配 %s 个候选词", len(candidates))
    matched = scan_english_sentences(build_form_map(candidates), Path(args.eng_sentences))
    LOGGER.info("命中英文句 %s 条", len(matched))
    examples, stats = match_examples(candidates, matched, links, cmn_sentences)
    write_examples(Path(args.out), examples)
    _write_json(Path(args.out_stats), stats)
    LOGGER.info(
        "Tatoeba 例句覆盖 %s/%s（%s）",
        stats["examples"],
        stats["candidates"],
        stats["coverage"],
    )
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    selected = read_candidates(Path(args.selected))
    reserve = read_candidates(Path(args.reserve))
    candidates = selected + reserve
    start = max(0, args.offset)
    end = start + args.limit if args.limit else None
    candidates = candidates[start:end]
    LOGGER.info("待生成候选词: %s（offset=%s）", len(candidates), start)
    combined, failures, usage, prompt_hash = run_generation(
        candidates,
        tatoeba_path=Path(args.tatoeba),
        generated_dir=Path(args.generated_dir),
        prompt_path=Path(args.prompt),
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        limit=None,
        no_tatoeba=args.no_tatoeba,
    )
    usage_payload = usage.to_dict()
    previous_failures: list[str] = []
    previous = _read_json_dict(WORK_DIR / "llm_usage.json")
    if previous:
        previous_usage = previous.get("usage")
        if isinstance(previous_usage, dict):
            for key in ("input_tokens", "output_tokens", "requests"):
                value = previous_usage.get(key)
                if isinstance(value, int):
                    usage_payload[key] += value
        raw_failures = previous.get("failures")
        if isinstance(raw_failures, list):
            previous_failures = [str(item) for item in raw_failures]
    _write_json(
        WORK_DIR / "llm_usage.json",
        {
            "usage": usage_payload,
            "failures": sorted(set(previous_failures) | set(failures)),
            "prompt_sha256": prompt_hash,
            "model": os.environ.get("ANTHROPIC_MODEL", "unknown"),
        },
    )
    if args.out:
        write_examples(Path(args.out), combined)
    LOGGER.info(
        "已有例句 %s 条，失败 %s 条；token 用量 %s",
        len(combined),
        len(failures),
        usage.to_dict(),
    )
    if failures:
        LOGGER.warning("未生成例句的单词（前 20 个）: %s", failures[:20])
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    selected = read_candidates(Path(args.selected))
    reserve = read_candidates(Path(args.reserve))
    tatoeba_examples = read_examples(Path(args.tatoeba))
    generated_examples = load_generated_examples(Path(args.generated_dir))
    LOGGER.info(
        "构建数据集: selected=%s reserve=%s tatoeba=%s generated=%s",
        len(selected),
        len(reserve),
        len(tatoeba_examples),
        len(generated_examples),
    )
    result = build_dataset(
        selected,
        reserve,
        tatoeba_examples,
        generated_examples,
        expect=args.expect,
        prefer_tatoeba=args.prefer_tatoeba,
    )
    write_final_dataset(Path(args.out), result.entries)
    write_meta(
        Path(args.meta),
        entries=result.entries,
        build_stats=result.stats,
        selection_stats=_read_json_dict(Path(args.selection_stats)),
        tatoeba_stats=_read_json_dict(Path(args.tatoeba_stats)),
        llm_usage=_read_json_dict(Path(args.usage)),
        model=os.environ.get("ANTHROPIC_MODEL", "unknown"),
        prompt_hash=prompt_sha256(Path(args.prompt)) if Path(args.prompt).exists() else None,
        source_paths=default_source_paths(),
    )
    LOGGER.info("写出 %s 条到 %s", len(result.entries), args.out)
    LOGGER.info("统计: %s", result.stats)

    report = validate_dataset(
        Path(args.out),
        expect=args.expect,
        forms_paths=[Path(args.selected), Path(args.reserve)],
    )
    for warning in report.warnings:
        LOGGER.warning(warning)
    if not report.ok:
        for error in report.errors[:20]:
            LOGGER.error(error)
        return 1
    LOGGER.info("校验通过: %s", report.stats)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report = validate_dataset(
        Path(args.path),
        expect=args.expect,
        forms_paths=[Path(args.selected), Path(args.reserve)],
    )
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
        description="构建 8000 个高质量英语单词 JSONL 数据集",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="下载 ECDICT 与 Tatoeba 数据")
    download.set_defaults(func=cmd_download)

    select = subparsers.add_parser("select", help="解析 ECDICT 并筛选 8000 词")
    select.add_argument("--ecdict", default=str(ECDICT_PATH))
    select.add_argument("--travel-words", default=str(TRAVEL_WORDS_PATH))
    select.add_argument("--target", type=int, default=8000)
    select.add_argument("--reserve", type=int, default=300)
    select.add_argument("--travel-cap", type=int, default=300)
    select.add_argument("--out-selected", default=str(SELECTED_PATH))
    select.add_argument("--out-reserve", default=str(RESERVE_PATH))
    select.add_argument("--out-stats", default=str(SELECTION_STATS_PATH))
    select.set_defaults(func=cmd_select)

    tatoeba = subparsers.add_parser("tatoeba", help="匹配 Tatoeba 英中例句")
    tatoeba.add_argument("--selected", default=str(SELECTED_PATH))
    tatoeba.add_argument("--reserve", default=str(RESERVE_PATH))
    tatoeba.add_argument("--cmn-sentences", default=str(TATOEBA_CMN_SENTENCES))
    tatoeba.add_argument("--links", default=str(TATOEBA_LINKS))
    tatoeba.add_argument("--eng-sentences", default=str(TATOEBA_ENG_SENTENCES))
    tatoeba.add_argument("--out", default=str(TATOEBA_EXAMPLES_PATH))
    tatoeba.add_argument("--out-stats", default=str(TATOEBA_STATS_PATH))
    tatoeba.set_defaults(func=cmd_tatoeba)

    examples = subparsers.add_parser("examples", help="用 DeepSeek 生成缺失例句")
    examples.add_argument("--selected", default=str(SELECTED_PATH))
    examples.add_argument("--reserve", default=str(RESERVE_PATH))
    examples.add_argument("--tatoeba", default=str(TATOEBA_EXAMPLES_PATH))
    examples.add_argument("--generated-dir", default=str(GENERATED_DIR))
    examples.add_argument("--prompt", default=str(PROMPT_PATH))
    examples.add_argument("--concurrency", type=int, default=LLM_CONCURRENCY)
    examples.add_argument("--batch-size", type=int, default=LLM_BATCH_SIZE)
    examples.add_argument("--limit", type=int, default=None)
    examples.add_argument("--offset", type=int, default=0)
    examples.add_argument("--no-tatoeba", action="store_true")
    examples.add_argument("--out", default=None)
    examples.set_defaults(func=cmd_examples)

    build = subparsers.add_parser("build", help="合并例句并写出最终 JSONL")
    build.add_argument("--selected", default=str(SELECTED_PATH))
    build.add_argument("--reserve", default=str(RESERVE_PATH))
    build.add_argument("--tatoeba", default=str(TATOEBA_EXAMPLES_PATH))
    build.add_argument("--generated-dir", default=str(GENERATED_DIR))
    build.add_argument("--out", default=str(FINAL_WORDS_PATH))
    build.add_argument("--meta", default=str(FINAL_META_PATH))
    build.add_argument("--selection-stats", default=str(SELECTION_STATS_PATH))
    build.add_argument("--tatoeba-stats", default=str(TATOEBA_STATS_PATH))
    build.add_argument("--usage", default=str(WORK_DIR / "llm_usage.json"))
    build.add_argument("--prompt", default=str(PROMPT_PATH))
    build.add_argument("--expect", type=int, default=8000)
    build.add_argument(
        "--prefer-tatoeba",
        action="store_true",
        help="优先使用 Tatoeba 例句；默认优先使用 DeepSeek 生成例句",
    )
    build.set_defaults(func=cmd_build)

    validate = subparsers.add_parser("validate", help="校验最终 JSONL")
    validate.add_argument("path", nargs="?", default=str(FINAL_WORDS_PATH))
    validate.add_argument("--selected", default=str(SELECTED_PATH))
    validate.add_argument("--reserve", default=str(RESERVE_PATH))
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
