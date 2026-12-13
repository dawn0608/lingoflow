# lingoflow

个人英语学习平台（前后端开发中），主打 **每日 8 词 × 1,000 天渐进学习 + AI 主题阅读文章联动**。

当前仓库已沉淀经过精修与校验的 **8,000 词精品静态词库**，可直接作为前后端应用的数据底座。

## 目录结构

```text
.
├── AGENTS.md            # 项目定位与词库契约（供 AI 协作开发读取）
├── README.md            # 项目与词库说明
└── data/
    ├── words.jsonl      # 8,000 词正式词库（1,000 天 × 每日 8 词）
    └── words.meta.json  # 词库维度统计与元数据摘要
```

## 词库概览（`data/words.jsonl`）

- **规模与排序**：恰好 `8,000` 条唯一词条（UTF-8 JSON Lines），按 `(day, rank, word)` 排序，覆盖 `day: 1..1000`，每天严格 8 词。
- **渐进难度**：分为 `level: 1..5` 五级梯度（L1 `1,606` / L2 `2,004` / L3 `1,995` / L4 `1,596` / L5 `799`），从四级基础唤醒平滑过渡到高阶精读。
- **主题聚类**：每组 8 词按 16 个标准化主题预聚类（99.7% 高度语义内聚、日均 2.91 种词性、零同日词族冲突），便于 AI 基于当天 8 词生成自然连贯的主题阅读短文。
- **内容质量**：统一采用标准通用美式单 IPA 音标（零乱码）、DeepSeek 精修现代核心释义、词均 2.98 条母语高频搭配及中英文零重复的多样化例句。

### 单条数据样例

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

### 字段速查

| 字段 | 说明 |
| --- | --- |
| `word` | 小写纯字母单词（唯一主键，主流美式拼写） |
| `phonetic` | 单一标准通用美式 IPA 音标 |
| `level` | 综合难度等级 `1..5` |
| `rank` | 语料词频排名（越小越常用） |
| `day` | 预编排学习日 `1..1000`（每天恰好 8 词） |
| `topic` | 16 个标准化主题枚举之一 |
| `forms` | 合法词形变化列表（不含原词，用于文章内高亮与挖空测验） |
| `lemma` | 可选，派生/屈折词指向库内原词（如 `abandoned` → `abandon`） |
| `senses` | 1–3 组现代精修词性与中文释义（`senses[0]` 为核心常用义） |
| `collocations` | 2–3 条高频地道搭配（`en` / `zh`） |
| `example` | 紧扣核心义项的自然英文例句与中文翻译（`en` / `zh`） |
| `tags` | `cet4`、`cet6`、`ielts`、`toefl`、`oxford`、`travel` 参考标签 |

## 数据来源与许可

- **ECDICT**（<https://github.com/skywind3000/ECDICT>，MIT License）：基础词表、词频、考试标签与词形变化。
- **ipa-dict `en_US`**（<https://github.com/open-dict-data/ipa-dict>，MIT License）：标准通用美式 IPA 音标。
- **DeepSeek (`deepseek-flash`)**：精修现代中文释义、高频搭配、多样化例句与主题归类。
