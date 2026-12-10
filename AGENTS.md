# lingoflow 开发规范

继承全局 `AGENTS.md`；本文件仅记录本项目特有事实、命令与硬约束。

## 项目定位

- 构建 8,000 词高质量英语词汇 JSONL 数据集（`data/words.jsonl`）的 Python 数据流水线，融合 ECDICT 词库释义、Tatoeba 候选例句与 DeepSeek 批量生成例句。

## 常用命令

- 安装同步：`uv sync`
- 代码与类型检查：`uv run ruff check .`、`uv run ruff format --check .`、`uv run pyright`
- 单元测试：`uv run pytest -q`
- 数据校验与流水线：`uv run lingoflow validate data/words.jsonl --expect 8000`；完整复现命令见 [README.md](README.md)

## 目录与模块

- `src/lingoflow/`：核心流水线包（`cli.py`、`pipeline.py`、`ecdict.py`、`selection.py`、`senses.py`、`tatoeba.py`、`llm.py`、`examples.py`、`schema.py`、`config.py`）
- `prompts/`：例句生成 Markdown 提示词模板（`generate_examples.md`）
- `data/`：正式交付物（`words.jsonl`、`words.meta.json`、`SOURCES.md`、`travel_words.txt`）；`data/raw/` 与 `data/work/` 为已忽略的本地中间目录
- `tests/`：pytest 单元测试（含 `respx` HTTP mock）
- `docs/`：流水线设计文档

## 项目约束

- Python `>=3.12`，依赖通过 `uv add` / `uv remove` 增删、`uv lock` 更新，禁止手改 `uv.lock`。
- `prompts/` 模板纳入版本管理，变量用 `{}`、字面量花括号用 `{{}}` 转义；修改提示词或例句生成逻辑时先用小样本冒烟（`--limit`）并验收真实输出。
- `examples` 复用环境中的 `ANTHROPIC_BASE_URL`、`ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_MODEL`，按批写 `data/work/generated/` 支持断点续跑，禁止打印或落盘凭据。
- `data/words.jsonl` 须严格满足 8,000 条唯一小写纯字母词（3–20 位）、有效音标与释义、无重复例句及 Tatoeba `source_id` 署名要求；`data/words.jsonl` 与 `data/words.meta.json` 为正式产物，不得随意清空或覆盖。

## 按任务查阅

| 涉及任务 | 先读文档 |
| --- | --- |
| 选词、释义、Tatoeba 匹配与 DeepSeek 生成口径 | [数据流水线设计](docs/data-pipeline.md) |
| 词库与例句许可及署名要求 | [数据来源与许可](data/SOURCES.md) |
