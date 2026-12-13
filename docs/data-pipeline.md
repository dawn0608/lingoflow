# 数据构建流水线

## 目标

构建面向个人前端英语学习（**每日 8 词 × 1,000 天 + AI 基于当天 8 词生成主题阅读文章**）的 8,000 词高质量词库 [data/words.jsonl](../data/words.jsonl)，实现：

1. **选词扎实无水词**：覆盖四级/六级/雅思/托福/牛津 3000 核心词及旅行/现代生活职场高频词，剔除人名地名、英美拼写重复、废词与超低龄小学基础词；
2. **单一标准音标**：采用 MIT 许可 `open-dict-data/ipa-dict`（`en_US.txt`）通用美式 IPA，零编码乱码；
3. **DeepSeek 深度精修**：清理老旧 ECDICT 脏释义，统一产出按常用度排序的现代核心释义、2–3 条母语高频搭配、多样化自然例句与语义主题/场景标注；
4. **千天语义聚类编排**：确定性分配 `day: 1..1000`，每天严格 8 词，难度平滑爬坡、主题高内聚、词性均衡、同日零同词族撞车，保障 AI 生成的主题文章自然连贯。

## 数据流

```text
ECDICT + ipa-dict(en_US) + travel/modern_words
        │
        ▼  select（拼写去重 / 质量过滤 / 5 级分位数难度分级）
data/work/selected.jsonl (8,000) + reserve.jsonl (300)
        │
        ▼  enrich（DeepSeek 官方 OpenAI 兼容 API，batch=12，断点续跑）
data/work/enriched/*.jsonl（精修释义 / 高频搭配 / 多样例句 / topic+scene）
        │
        ▼  schedule + build（1,000 天 × 8 词聚类编排 / 去重 / 补 reserve）
data/words.jsonl + data/words.meta.json
        │
        ▼  validate（全量 Schema / IPA 白名单 / 千天完整性 / 词形命中校验）
```

## 选词与难度分级（`select`）

- **词形范围**：小写纯字母、长度 3–20；排除功能词、敏感词、基础基数词/星期月份、超低龄小学铁熟词、古旧拼写与商标词。
- **权威来源白名单**：仅纳入含 `cet4`/`cet6`/`ielts`/`toefl`/`oxford` 或位于 `data/travel_words.txt` / `data/modern_words.txt` 的词，从根源阻断无标签人名/地名与纯分词混入。
- **英美拼写去重**：内置显式映射表与后缀规则，保留国际更通行的主流美式拼写（如 `behavior`、`center`、`airplane`、`cigarette`），并将被合并变体的考试标签保留到主词。
- **屈折词清洗**：对原词也在池内的屈折词，仅保留具有独立高频 `adj./n./prep./conj.` 用法的词（如 `abandoned`、`advanced`、`regarding`），剔除纯复数/纯动词变形占位。
- **5 级渐进难度（`level: 1..5`）**：先选出最高价值的 8,000 词（+ 300 reserve），再基于考试层级、Oxford 3000、Collins 星级与真实语料词频 `min(bnc, frq)` 计算连续难度分，按 `20% / 25% / 25% / 20% / 10%` 精确划为：
  - `Level 1`（1,600 词，Day 1–200）：高频基础唤醒；
  - `Level 2`（2,000 词，Day 201–450）：四级核心与实用日常；
  - `Level 3`（2,000 词，Day 451–700）：六级与职场/现代媒体；
  - `Level 4`（1,600 词，Day 701–900）：雅思/托福读写进阶；
  - `Level 5`（800 词，Day 901–1000）：高阶精准表达与精读词。

## 单一标准音标（`ipa.py`）

- 主源为 `open-dict-data/ipa-dict` 的 `en_US.txt`（12.5 万+ 通用美式 IPA），多读音取第一常见读音。
- 若未命中，则回退到规范清洗后的 ECDICT 音标（修复 `є→ɛ`、`^→ɡ`、`,` 多变体等历史乱码）。
- 极少数现代新词若两处均缺失，交由 DeepSeek 补齐，并统一通过严格 IPA 字符白名单检验。

## DeepSeek 官方 API 批量精修（`enrich`）

- 端点：`POST ${DEEPSEEK_BASE_URL}/chat/completions`（默认 `https://api.deepseek.com`），模型默认 `deepseek-chat`，鉴权 `Authorization: Bearer ${DEEPSEEK_API_KEY}`，开启 `response_format={"type": "json_object"}`。
- 提示词模板：[prompts/enrich_words.md](../prompts/enrich_words.md)。每批默认 12 词，保证注意力集中与输出结构稳定；遇截断、JSON 错误或单条校验失败自动拆半批/单词重试。
- 本地强校验：
  - 保留已有权威 `ipa-dict` 音标不被改写；
  - `senses` 统一精简词性（`vt.`/`vi.` 合并为 `v.`），1–3 个词性、纯简体中文无英文残留；
  - `collocations` 2–3 条，英文含目标词或其变形、中文自然准确；
  - `example` 英文 7–28 词、含目标词或其变形、首尾标点规范，强制多样化主语与句式压低 `"The "` 开头比例；
  - `topic` 严格命中 16 个固定枚举，并附细分 `scene` 标签供聚类使用。
- 每批结果幂等写入 `data/work/enriched/<batch_id>.jsonl`，支持随时中断续跑。

## 千天语义聚类编排（`schedule.py`）

将最终 8,000 词确定性地编排为 **1,000 天 × 每日 8 词**：

1. **难度窗口分层**：按 `(level, rank, word)` 划分为每 100 天（800 词）一个难度窗口，保障整体由浅入深、同组难度差 ≤ 1。
2. **主题与场景内聚**：窗口内将 14 个具象主题按 `(scene 聚类大小, scene, rank)` 排序，并将 `action` / `description` 通用动/形容词按比例均匀配入具象主题日（每组优先 5–8 个同具象主题词 + 0–3 个通用衔接词），避免纯名词堆砌，也让 AI 成文更自然。
3. **相容尾数衔接**：单个具象主题尾数不足时，仅允许与预设相容主题对（如 `work+business`、`tech+science`、`nature+travel`、`emotion+social`、`society+law`）配对，杜绝毫不相干的词硬凑一天。
4. **词性均衡与同词族避让**：选词优先补齐组内稀缺词性；全局扫描并交换消除同 `lemma` 及近亲词干（如 `abandon` 与 `abandoned`）的同日撞车；窗口内按主题轮转交错排日，保持每天的新鲜感。

## 最终校验（`validate`）

`uv run lingoflow validate data/words.jsonl --expect 8000` 检查：

- 恰好 8,000 条唯一单词，Schema 100% 合法；
- 音标 100% 符合严格标准 IPA 字符白名单；
- `day` 严格覆盖 `1..1000` 且每天恰好 8 词，同日零同词根冲突；
- 例句 `en` 与 `zh` 均零重复，且每条例句与每条搭配均包含目标词或其合法变形；
- 输出难度、主题、标签、搭配密度及 `"The "` 开头比例统计（超 25% 自动告警）。
