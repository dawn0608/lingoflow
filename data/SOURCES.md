# 数据来源与许可

## ECDICT

- 仓库：<https://github.com/skywind3000/ECDICT>
- 许可：MIT
- 使用内容：候选词表、考试与牛津标签（`cet4/cet6/ielts/toefl/oxford/zk/gk/gre`）、BNC/FRQ 词频、Collins 星级、词形变化（`exchange`）及参考释义。
- 下载地址：<https://raw.githubusercontent.com/skywind3000/ECDICT/master/ecdict.csv>
- 下载文件的 SHA256 记录在 `data/words.meta.json` 的 `sources_sha256` 中。

## ipa-dict (`en_US`)

- 仓库：<https://github.com/open-dict-data/ipa-dict>
- 许可：MIT
- 使用内容：单一最常见通用美式英语标准 IPA 音标（`en_US.txt`）。
- 下载地址：<https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/data/en_US.txt>
- 下载文件的 SHA256 记录在 `data/words.meta.json` 的 `sources_sha256` 中。

## DeepSeek 生成与精修

- 词条的精修现代释义（`senses`）、高频搭配（`collocations`）、多样化例句（`example`）、语义主题（`topic`）及极少数缺失音标的 IPA 补全，均由 DeepSeek 官方 API（`deepseek-chat`）批量生成并经严格本地校验。
- 生成模型、prompt SHA256、生成时间、token 用量与编排统计记录在 `data/words.meta.json`。

## 人工精选词表

- `data/travel_words.txt`：旅行与生活补充词表。
- `data/modern_words.txt`：现代互联网、职场、健康与日常高频补充词表。
