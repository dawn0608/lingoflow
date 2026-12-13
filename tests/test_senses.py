from __future__ import annotations

from lingoflow.senses import normalize_pos, parse_senses


def test_parse_multiple_parts_of_speech_merges_vt_vi() -> None:
    senses = parse_senses("n. 苹果, 苹果树\nvt. 放弃, 抛弃\nvi. 屈服\n[计] 苹果")
    assert [sense.pos for sense in senses] == ["n.", "v."]
    assert senses[0].cn == ("苹果", "苹果树")
    assert senses[1].cn == ("放弃", "抛弃", "屈服")


def test_domain_only_line_is_skipped() -> None:
    assert parse_senses("[计] n. 苹果") == []


def test_pos_aliases_and_simplified_chinese() -> None:
    assert normalize_pos("a.") == "adj."
    assert normalize_pos("ad.") == "adv."
    assert normalize_pos("vt.") == "v."
    assert normalize_pos("vi.") == "v."
    senses = parse_senses("a. 蘋果般的；獨特的")
    assert senses[0].pos == "adj."
    assert senses[0].cn[0] == "苹果般的"


def test_no_pos_marker_returns_empty() -> None:
    assert parse_senses("苹果, 苹果树") == []


def test_proper_name_and_dos_noise_are_dropped() -> None:
    assert parse_senses("n. 亚伦（男子名）") == []
    assert parse_senses("adj. 上等的 该命令用于提示用户作出选择") == []


def test_balanced_parentheses_are_preserved() -> None:
    senses = parse_senses("n. 玫瑰（蔷薇科）")
    assert senses[0].cn == ("玫瑰（蔷薇科）",)


def test_unbalanced_parenthesis_fragment_is_dropped() -> None:
    assert parse_senses("n. 犹太教的第一祭司长）") == []
