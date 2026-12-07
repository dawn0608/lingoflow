# 数据来源与许可

## ECDICT

- 仓库：<https://github.com/skywind3000/ECDICT>
- 许可：MIT
- 使用内容：单词、音标、词性与中文释义、考试标签（`cet4/cet6/ielts/toefl` 等）、词频、词形变化。
- 下载地址：<https://raw.githubusercontent.com/skywind3000/ECDICT/master/ecdict.csv>
- 下载文件的 SHA256 记录在 `data/words.meta.json` 的 `sources_sha256` 中。

## Tatoeba

- 站点：<https://tatoeba.org>
- 许可：CC BY 2.0 FR（<https://creativecommons.org/licenses/by/2.0/fr/>）
- 使用内容：少量英文例句及其中文翻译，`example.source == "tatoeba"`。默认构建优先 DeepSeek，Tatoeba 仅作兜底；若最终数据全部为 DeepSeek，则 Tatoeba 内容未进入交付文件。
- 署名：例句来自 Tatoeba 及其贡献者。每条 Tatoeba 例句在 `example.source_id` 中保留英文/中文句子 ID，格式为 `eng:<id>/cmn:<id>`，可按 ID 在 Tatoeba 站点追溯。
- 下载文件：
  - `cmn_sentences.tsv.bz2`
  - `cmn-eng_links.tsv.bz2`
  - `eng_sentences.tsv.bz2`

## DeepSeek 生成

- `example.source == "deepseek"` 的例句由当前 Claude Code 背后的 DeepSeek 通道批量生成。
- 生成模型、prompt SHA256、生成时间和 token 用量记录在 `data/words.meta.json`。

## 未使用的数据

- kajweb/dict、qwerty-learner 的例句数据因许可不明确，未纳入本数据集。
