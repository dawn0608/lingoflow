"""Shared configuration for the vocabulary dataset pipeline."""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WORK_DIR = DATA_DIR / "work"
GENERATED_DIR = WORK_DIR / "generated"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

ECDICT_PATH = RAW_DIR / "ecdict.csv"
TATOEBA_CMN_SENTENCES = RAW_DIR / "cmn_sentences.tsv.bz2"
TATOEBA_LINKS = RAW_DIR / "cmn-eng_links.tsv.bz2"
TATOEBA_ENG_SENTENCES = RAW_DIR / "eng_sentences.tsv.bz2"

SELECTED_PATH = WORK_DIR / "selected.jsonl"
RESERVE_PATH = WORK_DIR / "reserve.jsonl"
TATOEBA_EXAMPLES_PATH = WORK_DIR / "tatoeba_examples.jsonl"
TATOEBA_STATS_PATH = WORK_DIR / "tatoeba_stats.json"
SELECTION_STATS_PATH = WORK_DIR / "selection_stats.json"
CHECKSUMS_PATH = WORK_DIR / "checksums.txt"
FINAL_WORDS_PATH = DATA_DIR / "words.jsonl"
FINAL_META_PATH = DATA_DIR / "words.meta.json"
TRAVEL_WORDS_PATH = DATA_DIR / "travel_words.txt"
PROMPT_PATH = PROMPTS_DIR / "generate_examples.md"

ECDICT_URL = "https://raw.githubusercontent.com/skywind3000/ECDICT/master/ecdict.csv"
TATOEBA_URLS: dict[Path, str] = {
    TATOEBA_CMN_SENTENCES: (
        "https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2"
    ),
    TATOEBA_LINKS: ("https://downloads.tatoeba.org/exports/per_language/cmn/cmn-eng_links.tsv.bz2"),
    TATOEBA_ENG_SENTENCES: (
        "https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2"
    ),
}

TARGET_TAGS = ("cet4", "cet6", "ielts", "toefl")
ALL_TAGS = (*TARGET_TAGS, "travel", "general")

POS_ALIASES = {
    "n": "n.",
    "v": "v.",
    "vt": "vt.",
    "vi": "vi.",
    "adj": "adj.",
    "a": "adj.",
    "adv": "adv.",
    "ad": "adv.",
    "prep": "prep.",
    "conj": "conj.",
    "pron": "pron.",
    "num": "num.",
    "art": "art.",
    "int": "int.",
    "interj": "int.",
    "aux": "aux.",
    "abbr": "abbr.",
}
ALLOWED_POS = frozenset(POS_ALIASES.values())

# Function words and other low-value entries that should not occupy vocabulary
# slots. Content words (including basic verbs/nouns) are intentionally kept.
STOPWORDS = frozenset(
    {
        "the",
        "and",
        "but",
        "or",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "having",
        "he",
        "she",
        "it",
        "they",
        "we",
        "you",
        "me",
        "him",
        "her",
        "them",
        "us",
        "my",
        "your",
        "his",
        "its",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
        "there",
        "then",
        "than",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "what",
        "some",
        "any",
        "each",
        "every",
        "both",
        "few",
        "more",
        "most",
        "other",
        "same",
        "such",
        "only",
        "very",
        "just",
        "also",
        "too",
        "so",
        "no",
        "not",
        "up",
        "down",
        "off",
        "out",
        "over",
        "under",
        "again",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "about",
        "across",
        "along",
        "among",
        "around",
        "behind",
        "beside",
        "beyond",
        "near",
        "since",
        "until",
        "unless",
        "although",
        "though",
        "because",
        "whether",
        "either",
        "neither",
        "nor",
        "yet",
        "still",
        "already",
        "ever",
        "never",
        "always",
        "often",
        "sometimes",
        "usually",
        "shall",
        "should",
        "will",
        "would",
        "can",
        "could",
        "may",
        "might",
        "must",
        "ought",
        "upon",
        "onto",
        "within",
        "without",
        "per",
        "via",
        "etc",
        "yes",
        "none",
        "nothing",
        "nobody",
        "nowhere",
        "here",
        "something",
        "anything",
        "everything",
        "someone",
        "anyone",
        "everyone",
        "somebody",
        "anybody",
        "everybody",
        "somewhere",
        "anywhere",
        "everywhere",
        "whatever",
        "whenever",
        "wherever",
        "whoever",
        "whichever",
        "however",
        "therefore",
        "thus",
        "hence",
        "moreover",
        "furthermore",
        "besides",
        "otherwise",
        "instead",
        "rather",
        "quite",
        "enough",
        "much",
        "many",
    }
)

SENSITIVE_WORDS = frozenset(
    {
        "asshole",
        "bastard",
        "bitch",
        "cunt",
        "damn",
        "dick",
        "faggot",
        "fuck",
        "fucking",
        "nigger",
        "porn",
        "pussy",
        "rape",
        "retard",
        "sex",
        "shit",
        "slut",
        "whore",
    }
)

TATOEBA_NAMES = frozenset(
    {
        "tom",
        "mary",
        "john",
        "james",
        "david",
        "michael",
        "robert",
        "peter",
        "susan",
        "linda",
        "sarah",
        "jane",
        "alice",
        "bob",
        "mike",
        "jack",
        "bill",
        "anna",
        "kate",
    }
)

MIN_TAG_COUNTS = {
    "cet4": 500,
    "cet6": 500,
    "ielts": 500,
    "toefl": 500,
    "travel": 100,
}

DEFAULT_TARGET = 8000
DEFAULT_RESERVE = 300
DEFAULT_TRAVEL_CAP = 300
GENERAL_FREQ_LIMIT = 20_000
UNKNOWN_FREQ = 1_000_000

LLM_BATCH_SIZE = 25
LLM_CONCURRENCY = 4
LLM_MAX_TOKENS = 8192
LLM_TEMPERATURE = 0.6
ANTHROPIC_VERSION = "2023-06-01"

WORD_RE = re.compile(r"^[a-z]{3,20}$")
CJK_RE = re.compile(r"[一-鿿]")
URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
