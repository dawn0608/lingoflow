# lingoflow 开发规范

继承全局 `AGENTS.md`；本文件仅记录本项目特有事实、命令与硬约束。

## 项目定位

- 构建 8,000 词（1,000 天 × 每日 8 词）高质量英语学习 JSONL 词库（`data/words.jsonl`）的 Python 数据流水线，融合 ECDICT 权威词频/变形、`ipa-dict` 标准美式 IPA、DeepSeek 官方 API 深度精修与千天语义聚类编排。

## 常用命令

- 安装同步：`uv sync`
- 代码与类型检查：`uv run ruff check .`、`uv run ruff format --check .`、`uv run pyright`
- 单元测试：`uv run pytest -q`
- 数据校验与流水线：`uv run lingoflow validate data/words.jsonl --expect 8000`；完整复现命令见 [README.md](README.md)

## 目录与模块

- `src/lingoflow/`：核心流水线包（`cli.py`、`config.py`、`ipa.py`、`ecdict.py`、`senses.py`、`selection.py`、`llm.py`、`schedule.py`、`pipeline.py`、`validate.py`、`schema.py`）
- `prompts/`：DeepSeek 词条精修 Markdown 提示词模板（`enrich_words.md`）
- `data/`：正式交付物（`words.jsonl`、`words.meta.json`、`SOURCES.md`、`travel_words.txt`、`modern_words.txt`）；`data/raw/` 与 `data/work/` 为已忽略的本地中间目录
- `tests/`：pytest 单元测试（含 `respx` HTTP mock）
- `docs/`：流水线设计文档

## 项目约束

- Python `>=3.12`，依赖通过 `uv add` / `uv remove` 增删、`uv lock` 更新，禁止手改 `uv.lock`。
- `prompts/` 模板纳入版本管理，变量用 `{}`、字面量花括号用 `{{}}` 转义；修改提示词或精修逻辑时先用小样本冒烟（`--limit`）并验收真实输出。
- `enrich` 通过环境变量 `DEEPSEEK_API_KEY`（及可选 `DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`）调用 DeepSeek 官方 OpenAI 兼容接口，按批写 `data/work/enriched/` 支持断点续跑，禁止打印或落盘凭据。
- `data/words.jsonl` 须严格满足 8,000 条唯一小写纯字母词（3–20 位）、严格标准 IPA 音标、1,000 天×每日 8 词无同词根冲突、中英文例句零重复、例句与搭配均命中目标词或其变形；`data/words.jsonl` 与 `data/words.meta.json` 为正式产物，不得随意清空或覆盖。

## 按任务查阅

| 涉及任务 | 先读文档 |
| --- | --- |
| 选词、难度分级、DeepSeek 精修与千天编排口径 | [数据流水线设计](docs/data-pipeline.md) |
| 词库与音标许可说明 | [数据来源与许可](data/SOURCES.md) |
