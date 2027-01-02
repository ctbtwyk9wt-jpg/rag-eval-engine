"""What kind of value a question asks for, and whether a sentence holds one.

"How long does it take to convert a PDF?" wants a duration. A sentence that shares its words but
names no duration, such as "PDF files must be converted first", does not answer it.
"""

from __future__ import annotations

import re

NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half|once|twice"
    r"|first|second|third|hundred|thousand|million|percent|no limit|unlimited)"
)
UNIT = r"(?:milliseconds?|ms|seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?)"
DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?"
MONTH = (
    r"(?:january|february|march|april|june|july|august|september|october|november|december"
    r"|may \d)"
)
VALUES = {
    "money": re.compile(r"[$€£]\s?\d|\bfree\b|\bno (?:charge|cost|extra)\b", re.IGNORECASE),
    "time": re.compile(
        rf"(?:\d|\b{NUMBER_WORD})[\s-](?:(?:business|calendar|consecutive|working)\s)?{UNIT}\b"
        rf"|\b(?:every|each|per|next|a|an)\s{UNIT}\b|\b\d\d:\d\d\b|\b{DAY}\b|\b{MONTH}\b"
        r"|\b(?:hourly|daily|weekly|monthly|quarterly|yearly|annually|immediately|at once"
        r"|continuously|permanent|never|always)\b",
        re.IGNORECASE,
    ),
    "day": re.compile(
        rf"\b(?:{DAY}|{MONTH}|(?:{NUMBER_WORD}|last) (?:business )?day)\b", re.IGNORECASE
    ),
    "cause": re.compile(
        r"\b(?:because|caused?|due to|made|led to|so that|root cause|what happened)\b",
        re.IGNORECASE,
    ),
    "number": re.compile(rf"(?<![\w-])[$€£]?\d|\b{NUMBER_WORD}\b", re.IGNORECASE),
}
# Codes contain digits but are not amounts.
CODE_RE = re.compile(r"\bHTTP \d{3}\b|\b[a-z]+-\d+\b|`[^`]*`", re.IGNORECASE)
ASKED = [
    ("money", r"\bhow much\b.*\b(?:cost|pay|charged?)\b|\bcosts?\b|\bprices?\b|\bfees?\b"),
    ("day", r"\b(?:what|which) (?:day|date|month)s?\b"),
    ("cause", r"\bwhat (?:caused|was the cause)\b|^why\b"),
    (
        "time",
        rf"\bhow (?:long|often|soon|quickly|fast|early|late|frequently|regularly)\b"
        rf"|\bhow many {UNIT}\b|\b(?:what|which) (?:time|interval|duration)\b"
        r"|\bdeadline\b|^when (?:did|was|were|will)\b",
    ),
    ("number", r"\bhow (?:many|much|big|large|far|high)\b|\bwhat (?:size|number|percentage)\b"),
]
ASKED_RE = [(kind, re.compile(pattern, re.IGNORECASE)) for kind, pattern in ASKED]


def wanted_value(question: str) -> str | None:
    """The kind of value asked for, or None when any sentence may be the answer."""
    return next((kind for kind, pattern in ASKED_RE if pattern.search(question)), None)


def holds_value(sentence: str, kind: str | None) -> bool:
    return kind is None or VALUES[kind].search(CODE_RE.sub(" ", sentence)) is not None
