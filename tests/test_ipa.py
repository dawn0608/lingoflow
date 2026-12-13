from __future__ import annotations

from lingoflow.ipa import (
    is_valid_ipa,
    load_ipa_dict,
    normalize_ecdict_ipa,
    normalize_ipa,
    resolve_phonetic,
)


def test_normalize_ipa_takes_primary_and_validates() -> None:
    assert normalize_ipa("/əˈbændən/, /əˈbændən/") == "/əˈbændən/"
    assert normalize_ipa("/ˈgɑɹdən/") == "/ˈɡɑɹdən/"
    assert normalize_ipa("") is None
    assert normalize_ipa("苹果") is None


def test_normalize_ecdict_ipa_fixes_legacy_encoding() -> None:
    assert normalize_ecdict_ipa("ə'bændən") == "/əˈbændən/"
    assert normalize_ecdict_ipa("ˈєəriəl") == "/ˈɛəriəl/"
    assert normalize_ecdict_ipa("ˈkæti^əraiz") == "/ˈkætiɡəraiz/"
    assert (
        normalize_ecdict_ipa(",ænekˈdəutl") == "/ænekˈdəutl/"
        or normalize_ecdict_ipa("ˈsenti,miːtə(r)") == "/ˈsenti/"
    )
    assert normalize_ecdict_ipa("kənˈtendə(r)") == "/kənˈtendər/"


def test_is_valid_ipa_rejects_bad_chars() -> None:
    assert is_valid_ipa("/əˈbændən/")
    assert not is_valid_ipa("/ˈєəriəl/")
    assert not is_valid_ipa("/ˈkæti^əraiz/")
    assert not is_valid_ipa("/,ænekˈdəutl/")
    assert not is_valid_ipa("no_slashes")


def test_load_ipa_dict_and_resolve(tmp_path) -> None:
    ipa_file = tmp_path / "en_US.txt"
    ipa_file.write_text(
        "abandon\t/əˈbændən/\nwebsite\t/ˈwɛbˌsaɪt/, /ˈwɛbsaɪt/\n",
        encoding="utf-8",
    )
    mapping = load_ipa_dict(ipa_file)
    assert mapping == {
        "abandon": "/əˈbændən/",
        "website": "/ˈwɛbˌsaɪt/",
    }
    assert resolve_phonetic("website", mapping, "") == "/ˈwɛbˌsaɪt/"
    assert resolve_phonetic("custom", mapping, "ˈkʌstəm") == "/ˈkʌstəm/"
    assert resolve_phonetic("unknown", mapping, "") is None
