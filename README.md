# lingoflow

构建约 8000 个高质量英语单词数据集，覆盖 CET4、CET6、IELTS、TOEFL 以及出国旅行/生活场景。单词、音标和中文释义来自 ECDICT；例句默认由当前 Claude Code 背后的 DeepSeek 通道生成。Tatoeba 英中句对会作为候选采集，但因其质量不一致，默认仅作兜底，可用 `--prefer-tatoeba` 切换优先级。

## 数据文件

- `data/words.jsonl`：最终数据集，恰好 8000 行，每行一个 JSON。
- `data/words.meta.json`：词数、tag/来源统计、生成模型、prompt 与源文件 SHA256、token 用量。
- `data/SOURCES.md`：数据来源、许可与署名。
- `data/travel_words.txt`：旅行/生活补充词表。

### 每行格式

```json
{
  "word": "abandon",
  "phonetic": "/əˈbændən/",
  "senses": [
    {"pos": "v.", "cn": ["放弃", "抛弃", "遗弃"]},
    {"pos": "n.", "cn": ["放任", "放纵"]}
  ],
  "example": {
    "en": "They had to abandon the car and walk the rest of the way.",
    "zh": "他们不得不弃车，步行走完剩下的路。",
    "source": "deepseek"
  },
  "tags": ["cet4", "cet6", "ielts"]
}
```

- `senses`：1–3 个词性，每个词性 1–3 个常见中文义项。
- `example.source`：`tatoeba` 或 `deepseek`；Tatoeba 例句额外带 `source_id`。
- `tags`：`cet4`、`cet6`、`ielts`、`toefl`、`travel`、`general` 的子集。
- 单词为小写纯字母、长度 3–20；不含 1–2 字母词、功能词和敏感词。

## 复现流程

```bash
uv sync
uv run lingoflow download
uv run lingoflow select --target 8000 --reserve 300
uv run lingoflow tatoeba
uv run lingoflow examples --limit 40 --out data/work/sample.jsonl   # 小样本冒烟
# 全量生成可分 3 段执行；--no-tatoeba 确保每个词都有 DeepSeek 例句。
# 中断后重跑同一命令即可断点续跑。
uv run lingoflow examples --offset 0 --limit 3000 --concurrency 4 --no-tatoeba
uv run lingoflow examples --offset 3000 --limit 3000 --concurrency 4 --no-tatoeba
uv run lingoflow examples --offset 6000 --limit 3000 --concurrency 4 --no-tatoeba
uv run lingoflow build --expect 8000
# 如需优先采用 Tatoeba 例句：去掉 --no-tatoeba，并改用
# uv run lingoflow build --expect 8000 --prefer-tatoeba
uv run lingoflow validate data/words.jsonl --expect 8000
```

- `examples` 复用当前 Claude Code 环境中的 `ANTHROPIC_BASE_URL`、`ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_MODEL`，不读取或打印额外密钥。
- `data/raw/` 与 `data/work/` 已加入 `.gitignore`；`examples` 每批写入独立文件，中断后重跑同一命令即可续跑。
- 详细设计见 `docs/data-pipeline.md`。

## 质量检查

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
```

最终校验会检查：8000 条、唯一单词、schema、音标格式、例句含目标词或变形、中文翻译、Tatoeba `source_id`、无重复例句、tag 覆盖。

## 许可

数据来源与许可见 `data/SOURCES.md`。ECDICT 为 MIT；Tatoeba 例句为 CC BY 2.0 FR，使用时会署名并保留句子 ID。
