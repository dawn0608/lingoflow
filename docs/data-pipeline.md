# 数据构建流水线

## 目标

从公开词库筛选约 8000 个高质量英语单词，为每个单词补齐音标、词性/中文释义、英文例句和中文翻译，输出 `data/words.jsonl`。单词与基础释义使用 ECDICT；例句通过当前 Claude Code 的 DeepSeek 网关批量生成。Tatoeba 英中句对会作为候选采集，但实测质量不一致，默认仅作兜底；`build --prefer-tatoeba` 可切换为 Tatoeba 优先。

## 数据流

```text
ECDICT (ecdict.csv) ──► 解析/过滤/选词 ──► selected.jsonl + reserve.jsonl
                                                │
Tatoeba (cmn/eng TSV) ──► 变形匹配/评分 ──► tatoeba_examples.jsonl（候选/兜底）
                                                │
缺失例句 ──► DeepSeek Messages API ──► data/work/generated/*.jsonl
                                                │
               合并（默认 DeepSeek 优先，Tatoeba 兜底）/补 reserve/校验
                                                │
                         data/words.jsonl ◄────┘
                         words.meta.json
```

## 选词规则

- 只保留小写纯字母、长度 3–20 的 ECDICT 词条；排除 1–2 字母词、功能词和敏感词。
- 必须有非空音标，且 `translation` 能解析出至少一个词性/中文义项。
- 目标 tag：`cet4`、`cet6`、`ielts`、`toefl`；`data/travel_words.txt` 中能在 ECDICT 命中的旅行/生活词追加 `travel`。
- 选取顺序：全部 CET4 → 全部 CET6 → 补齐 IELTS/TOEFL 最低覆盖 → 旅行/生活词 → IELTS/TOEFL 按词频补足 → 高频通用词补足。
- 词频取 `min(bnc, frq)` 中大于 0 的值；`0` 视为未知；`collins`/`oxford` 作同频 tie-breaker。
- 额外选约 300 个 reserve 词；生成例句失败时用 reserve 替换，保证最终恰好 8000 条。
- 最终检查 `cet4/cet6/ielts/toefl` 覆盖量，任一 tag 少于 500 时在统计中告警。

## 释义与音标

- `translation` 按 `n.`、`v.`、`vt.`、`vi.`、`adj.`、`adv.` 等词性标记切分；`a.` 归一为 `adj.`，`ad.` 归一为 `adv.`。
- 跳过 `[计]`、`[医]`、`[网络]`、`[地名]` 等专业域行；同一词性合并去重；最多 3 个词性、每个词性最多 3 个义项。
- 中文用 OpenCC `t2s` 转简体。
- 音标去空白、去 `[]`/`//`，`'` 转 `ˈ`，多个变体取第一个；无音标的词直接淘汰。

## Tatoeba 匹配

- 流式读取 `cmn_sentences.tsv.bz2`、`cmn-eng_links.tsv.bz2`、`eng_sentences.tsv.bz2`。
- 链接文件按中文句 ID 自动判断列方向，建立 `eng_id → cmn_id` 映射。
- 用 ECDICT `exchange` 的 `p/d/i/3/r/t/s` 变形做词边界匹配；无变形数据时使用简单后缀规则。
- 质量门槛：英文 5–25 词、首字母大写、以 `.?!` 结尾、无 URL/邮箱/中文；中文含 CJK、长度合理；敏感词过滤。
- 评分：精确词形优先、7–18 词优先、专名句降权；全局句子去重，一句只分配给一个词。
- 每条例句保留 `source_id`（`eng:<id>/cmn:<id>`），用于 Tatoeba CC BY 署名与追溯。
- 实测 Tatoeba 译文和语境质量不稳定，因此 `build` 默认优先 DeepSeek 例句，Tatoeba 仅填补 DeepSeek 缺失的词；`--prefer-tatoeba` 可反转优先级。

## DeepSeek 批量生成

- 端点：`POST ${ANTHROPIC_BASE_URL}/v1/messages`（base URL 已以 `/v1` 结尾时用 `/messages`）。
- 请求头：`Authorization: Bearer ${ANTHROPIC_AUTH_TOKEN}`、`anthropic-version: 2023-06-01`、`content-type: application/json`。
- 模型从 `ANTHROPIC_MODEL` 读取；token 只从环境变量读取，不打印、不落盘。
- 响应只取 `type == "text"` 的内容，忽略 `thinking`；`max_tokens=8192`，温度 0.6。
- 每批 25 词；`stop_reason=max_tokens`、JSON 解析失败或条目校验失败时拆半批/单词重试。
- 每条校验：包含目标词或合法变形、5–30 词、英文无中文、中文翻译含 CJK。
- 每批成功写入 `data/work/generated/<batch_id>.jsonl`，按 word 幂等；同一命令重跑可断点续跑。
- 持续失败的词由 reserve 词替换；不会写出缺字段的部分文件。

## 最终校验

`uv run lingoflow validate data/words.jsonl --expect 8000` 检查：

- 恰好 8000 条，单词唯一，schema 合法；
- 音标格式 `/.../`，`senses` 非空；
- 例句包含目标词或其变形，中文翻译含 CJK；
- Tatoeba 例句有 `source_id`；
- 无重复例句、无功能词/敏感词；
- 统计各 tag 与来源数量。

## 复现与许可

- `data/words.meta.json` 记录模型名、prompt SHA256、ECDICT/Tatoeba 文件 SHA256、token 用量。
- ECDICT 为 MIT；Tatoeba 为 CC BY 2.0 FR；DeepSeek 生成内容标注 `source: deepseek`。
- 详细许可与署名见 `data/SOURCES.md`。
