# lingoflow

构建 8,000 词（**1,000 天 × 每日 8 词**）高质量英语学习 JSONL 词库，专为个人前端每日精学 + AI 基于当天 8 词生成主题阅读文章设计。

核心数据融合：
- **ECDICT**（MIT）：权威学习词表筛选（CET4/CET6/IELTS/TOEFL/Oxford 3000）、词频、词形变化与原词关系；
- **ipa-dict `en_US`**（MIT）：单一最常见国际标准通用美式 IPA 音标；
- **DeepSeek 官方 API（`deepseek-chat`）**：批量精修现代核心释义、高频地道搭配、多样化自然例句与语义主题/场景标注；
- **千天智能编排**：按 5 级难度平滑递增 + 同主题/场景高内聚 + 词性配比均衡 + 防同词族撞车，预排为 `day: 1..1000`。

## 数据文件

- `data/words.jsonl`：最终数据集，恰好 8,000 行，按 `(day, rank, word)` 排序，每行一个 JSON。
- `data/words.meta.json`：词数、难度/主题/标签统计、编排质量指标、生成模型、prompt 与源文件 SHA256、token 用量。
- `data/SOURCES.md`：数据来源与开源许可说明。
- `data/travel_words.txt`：旅行/生活补充词表。
- `data/modern_words.txt`：现代互联网/职场/日常高频补充词表。

### 每行格式

```json
{
  "word": "abandon",
  "phonetic": "/əˈbændən/",
  "level": 1,
  "rank": 2057,
  "day": 142,
  "topic": "action",
  "forms": ["abandoned", "abandoning", "abandons"],
  "senses": [
    {"pos": "v.", "cn": ["放弃", "抛弃", "遗弃"]},
    {"pos": "n.", "cn": ["放任", "放纵"]}
  ],
  "collocations": [
    {"en": "abandon a plan", "zh": "放弃计划"},
    {"en": "abandon ship", "zh": "弃船逃生"},
    {"en": "with abandon", "zh": "尽情地；放纵地"}
  ],
  "example": {
    "en": "They had to abandon the car and walk the rest of the way home.",
    "zh": "他们不得不弃车，剩下的路步行回家。"
  },
  "tags": ["cet4", "cet6", "oxford", "toefl"]
}
```

- `level`：`1..5` 五级渐进难度（L1 基础唤醒 → L5 高阶精读）。
- `day`：`1..1000`，每天严格 8 词；支持前端直接切片按天学习（每天 8 词或 16 词）。
- `topic`：16 个标准化主题枚举（14 个具象主题 + `action`/`description` 2 个通用衔接主题）。
- `forms`：合法屈折变化列表（不含原词），用于 AI 文章中的目标词高亮与挖空测验。
- `lemma`：可选字段，仅当派生/屈折词的原型也在 8,000 词内时输出（如 `abandoned` → `"abandon"`）。
- `senses`：1–3 个精简现代词性（动词统一为 `v.`），按使用频率排序，第 1 项为核心义项。
- `collocations`：2–3 条母语高频搭配（`en`/`zh`）。

## 复现流程

```bash
uv sync
uv run lingoflow download
uv run lingoflow select --target 8000 --reserve 300

# 注入 DeepSeek 官方 API 环境变量（DEEPSEEK_BASE_URL/DEEPSEEK_MODEL 可选，默认官网 deepseek-chat）
export DEEPSEEK_API_KEY="<your-key>"

# 小样本冒烟验证
uv run lingoflow enrich --limit 48 --batch-size 12 --concurrency 4

# 全量精修（按批落盘 data/work/enriched/，中断后重跑自动断点续跑）
uv run lingoflow enrich --batch-size 12 --concurrency 16

# 合并、执行 1,000 天×8 词聚类编排、写出正式产物并自动校验
uv run lingoflow build --expect 8000
uv run lingoflow validate data/words.jsonl --expect 8000
```

- `data/raw/` 与 `data/work/` 已加入 `.gitignore`。
- 详细设计与编排口径见 [docs/data-pipeline.md](docs/data-pipeline.md)。

## 质量检查

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
```

最终校验会检查：8,000 条唯一词、Schema 合法性、标准 IPA 字符白名单（零乱码）、`day 1..1000` 每天恰好 8 词且无同词根冲突、中英文例句零重复、例句与搭配均命中目标词或其变形、`"The "` 模板开头比例监控及标签分布。

## 许可

详见 [data/SOURCES.md](data/SOURCES.md)。ECDICT 与 `open-dict-data/ipa-dict` 均为 MIT 许可；精修释义、搭配、主题与例句由 DeepSeek 官方 API 生成。
