"""Grounding checks: the code between generated text and the user.

Three questions are asked of any sentence, whoever wrote it:

1. Does every number in it match a value that a tool calculated?
2. Does it state a cause that no analysis established?
3. Does it say "rose" about something that fell?

Rule-generated text passes by construction (and tests prove it). The checks
exist for LLM-written text: if a rewrite fails, it is discarded and the
rule-generated text is used.

What number grounding can and cannot show: a number that matches nothing was
certainly not calculated. A number that matches something may still have been
attached to the wrong label. Restricting the comparison to the evidence a claim
cites keeps the second case rare; it does not eliminate it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from decisense.contracts.evidence import Evidence

# --------------------------------------------------------------------------- numbers

_MONTHS = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
# Things that contain digits but are labels, not quantities. Masked before numbers are read.
_LABEL_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b",  # 2026-07-14, with optional time
    r"\b\d{4}-?Q[1-4]\b",  # 2026-Q3
    r"\bQ[1-4]\s*\d{4}\b",  # Q3 2026
    r"\bQ[1-4]\b",  # Q3
    r"\b\d{4}-(?:0[1-9]|1[0-2])\b",  # 2026-07
    rf"\b(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",  # May 12, 2025
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})\.?\s+\d{{4}}\b",  # 12 May 2025
    rf"\b(?:{_MONTHS})\.?\s+\d{{4}}\b",  # May 2025
    r"\b\d+(?:\.\d+){2,}\b",  # version numbers: 1.0.0
    r"\b\d{1,2}:\d{2}\b",  # times
    r"\b[A-Za-z]+[-_]\d[\w-]*\b",  # codes: P-101, ev_12ab
    r"\b\d+(?:st|nd|rd|th)\b",  # ordinals
]
_LABELS = re.compile("|".join(f"(?:{p})" for p in _LABEL_PATTERNS), re.IGNORECASE)

MINUS = chr(0x2212)  # the typographic minus sign, which generated text sometimes uses
_NUMBER = re.compile(
    r"(?<![\w.,])"  # not in the middle of a word or another number
    r"(?P<sign>[-+" + MINUS + r"]?)"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)"
    r"(?P<frac>\.\d+)?"
    r"(?:(?P<tight>%|bn|[KkMmBb])|\s(?P<loose>%|percentage points?|percent|pp|thousand|million|billion))?"
    r"(?!\w)"  # '10in', '1kg', '3x' are parts of names, not numbers
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_PERCENT_SUFFIXES = {"%", "percent", "pp", "percentage point", "percentage points"}
SMALL_INTEGER_LIMIT = 10  # "top 3", "2 of 5": counts and ordinals are not checked
YEAR_RANGE = (1900, 2100)


@dataclass(frozen=True)
class NumberMention:
    text: str  # as written, e.g. "482.9K"
    value: float  # magnitude in plain units; the sign is kept separately
    tolerance: float  # half a unit of the last digit shown
    is_percent: bool
    negative: bool
    explicit_sign: bool
    start: int
    end: int


def _blank(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub(lambda m: " " * len(m.group()), text)


def mask_labels(text: str, names: Iterable[str] = ()) -> str:
    """Replace labels with spaces (same length, so positions in the text are preserved)."""
    masked = text
    for name in sorted({n for n in names if _is_text_label(n)}, key=len, reverse=True):
        # Whole occurrences only: a label must not erase part of a longer word or number.
        pattern = re.compile(r"(?<![\w.])" + re.escape(name) + r"(?![\w])")
        masked = _blank(masked, pattern)
    return _blank(masked, _LABELS)


def _is_text_label(name: str) -> bool:
    """A label that contains digits but is not itself a number, e.g. 'Tablet 10in'."""
    return len(name) >= 2 and any(c.isdigit() for c in name) and any(c.isalpha() for c in name)


def _numeric_labels(names: Iterable[str]) -> set[float]:
    """Category labels that are plain numbers ('0', '1', '404'). They name things; they are
    not quantities, so quoting one is not a claim that needs a calculation behind it."""
    found: set[float] = set()
    for name in names:
        text = name.strip()
        if text and text.replace(".", "", 1).isdigit():
            found.add(float(text))
    return found


def extract_numbers(text: str, names: Iterable[str] = ()) -> list[NumberMention]:
    """Quantities stated in `text`. `names` are labels (e.g. product names) to ignore."""
    mentions: list[NumberMention] = []
    names = list(names)
    numeric_labels = _numeric_labels(names)
    for match in _NUMBER.finditer(mask_labels(text, names)):
        integer = match.group("int")
        fraction = match.group("frac") or ""
        suffix = (match.group("tight") or match.group("loose") or "").lower()
        plain = not fraction and not suffix and "," not in integer
        magnitude = float(integer.replace(",", "") + fraction)
        if plain and magnitude <= SMALL_INTEGER_LIMIT:
            continue
        if not suffix and not match.group("sign") and magnitude in numeric_labels:
            continue
        if plain and len(integer) == 4 and YEAR_RANGE[0] <= magnitude <= YEAR_RANGE[1]:
            continue
        scale = _SCALE.get(suffix, 1.0)
        unit = scale * 10.0 ** -(len(fraction) - 1 if fraction else 0)
        sign = match.group("sign")
        mentions.append(
            NumberMention(
                text=match.group().strip(),
                value=magnitude * scale,
                tolerance=unit / 2.0 * (1 + 1e-7) + 1e-9,
                is_percent=suffix in _PERCENT_SUFFIXES,
                negative=sign in ("-", MINUS),
                explicit_sign=bool(sign),
                start=match.start(),
                end=match.end(),
            )
        )
    return mentions


# Values stored as a 0..1 fraction. Written as a percentage they are 100 times larger
# ("a 58.3% share" for 0.583); every other value is quoted as it is.
_FRACTION_FIELDS = frozenset(
    {
        "share", "customer_share", "value_share", "top_share", "top_decile_value_share",
        "top_10_customers_value_share", "repeat_customer_rate", "concentration", "percentile",
        "r_squared", "adj_r_squared", "weight",
    }
)  # fmt: skip
_KEY_SEPARATORS = re.compile(r"[.:]")


def _field(key: str) -> str:
    """Last segment of a value key: 'ev_1:members.West.share' -> 'share'."""
    return _KEY_SEPARATORS.split(key)[-1]


def _is_fraction(key: str) -> bool:
    return _field(key) in _FRACTION_FIELDS or "score_weights" in key


def matching_keys(mention: NumberMention, values: Mapping[str, float]) -> list[str]:
    """Keys of the calculated values this mention could be quoting."""
    keys = []
    for key, value in values.items():
        magnitude = abs(value)
        if mention.is_percent and _is_fraction(key):
            magnitude *= 100.0
        if abs(mention.value - magnitude) <= mention.tolerance:
            keys.append(key)
    return keys


def numeric_leaves(data: Any, prefix: str = "") -> dict[str, float]:
    """Every number inside a nested structure, keyed by its path.

    List items are keyed by a natural label when they have one, so a path reads like
    `by_dimension.category.contributors.Electronics.contribution_pct`.
    """
    found: dict[str, float] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, int | float):
            number = float(node)
            if not (math.isnan(number) or math.isinf(number)):
                found[path or "value"] = number
        elif isinstance(node, Mapping):
            for key, child in node.items():
                walk(child, f"{path}.{key}" if path else str(key))
        elif isinstance(node, list | tuple):
            for index, child in enumerate(node):
                label = str(index)
                if isinstance(child, Mapping):
                    for name in _LABEL_FIELDS:
                        if isinstance(child.get(name), str):
                            label = str(child[name])
                            break
                walk(child, f"{path}.{label}" if path else label)

    walk(data, prefix)
    return found


_LABEL_FIELDS = (
    "member", "label", "model", "segment", "entity", "group", "term", "dimension", "name",
)  # fmt: skip


def string_leaves(data: Any) -> set[str]:
    """Every string inside a nested structure (used to mask names that contain digits)."""
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, str):
            found.add(node)
        elif isinstance(node, Mapping):
            for child in node.values():
                walk(child)
        elif isinstance(node, list | tuple):
            for child in node:
                walk(child)

    walk(data)
    return found


# --------------------------------------------------------------------------- causal wording

_CAUSAL = re.compile(
    r"\b(caus(?:e|es|ed|ing|al|ally)|because of|due to|as a result of|"
    r"result(?:s|ed|ing)? (?:in|from)|led to|leads to|leading to|thanks to|owing to|triggered|"
    r"the reason (?:for|is|was|why))\b",
    re.IGNORECASE,
)
# A sentence that hedges or negates is not asserting a cause.
_HEDGE = re.compile(
    r"\b(not|no|never|cannot|can't|doesn't|does not|did not|didn't|isn't|is not|without|"
    r"rather than|whether|if|may|might|could|possibly|potentially|unknown|unclear|unconfirmed|"
    r"investigate|test|confirm|verify|hypothes\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"[.!?;\n](?=\s|$)")


def _sentence_start(text: str, position: int) -> int:
    last = 0
    for match in _SENTENCE_BREAK.finditer(text, 0, position):
        last = match.end()
    return last


def causal_claims(text: str) -> list[str]:
    """Causal phrases asserted without a hedge or negation earlier in the same sentence."""
    claims = []
    for match in _CAUSAL.finditer(text):
        lead_in = text[_sentence_start(text, match.start()) : match.start()]
        if not _HEDGE.search(lead_in):
            claims.append(match.group())
    return claims


# --------------------------------------------------------------------------- direction

_UP = r"rose|rises?|risen|increas\w*|grew|grow\w*|gain\w*|climb\w*|higher|up|above|improv\w*|more"
_DOWN = (
    r"fell|falls?|fallen|declin\w*|decreas\w*|drop\w*|down|lower|below|lost|loss(?:es)?|"
    r"shr[au]nk|contract\w*|fewer|less"
)
_DIRECTION = re.compile(rf"\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\b", re.IGNORECASE)
_DIRECTION_AFTER = re.compile(
    r"^\s*(?:(?P<up>above|higher|more|up)|(?P<down>below|lower|fewer|less|down))\b", re.IGNORECASE
)
# Values whose sign means "went up" or "went down".
_CHANGE_KEYS = (
    "percentage_change", "absolute_change", "total_change", "total_change_pct", "growth_pct",
    "change_vs_prior_pct", "change_vs_year_ago_pct", "recent_change_vs_year_ago_pct", "average_period_growth_pct", "deviation",
    "deviation_pct",
)  # fmt: skip
LOOK_BACK = 80


def direction_conflicts(
    text: str, values: Mapping[str, float], names: Iterable[str] = ()
) -> list[str]:
    """Places where the wording says one direction and the calculated change says the other."""
    conflicts = []
    for mention in extract_numbers(text, names):
        keys = matching_keys(mention, values)
        changes = [k for k in keys if _field(k) in _CHANGE_KEYS and values[k] != 0]
        signs = {1 if values[k] > 0 else -1 for k in changes}
        # Skip unless the number can only be quoting changes, and all of them point one way.
        if len(signs) != 1 or len(changes) != len(keys):
            continue
        actual = signs.pop()
        if mention.explicit_sign:
            claimed = -1 if mention.negative else 1
        else:
            after = _DIRECTION_AFTER.match(text[mention.end :])
            if after:
                claimed = 1 if after.group("up") else -1
            else:
                start = max(_sentence_start(text, mention.start), mention.start - LOOK_BACK)
                words = list(_DIRECTION.finditer(text[start : mention.start]))
                if not words:
                    continue
                claimed = 1 if words[-1].group("up") else -1
        if claimed != actual:
            conflicts.append(mention.text)
    return conflicts


# --------------------------------------------------------------------------- one entry point


@dataclass(frozen=True)
class GroundingIssue:
    code: str  # ungrounded_number | causal_language | direction_conflict
    message: str
    fragment: str


def evidence_values(evidence: Iterable[Evidence]) -> dict[str, float]:
    """All calculated values of several evidence objects, keyed `evidence_id:path`."""
    merged: dict[str, float] = {}
    for item in evidence:
        for key, value in item.values.items():
            merged[f"{item.id}:{key}"] = value
    return merged


def evidence_names(evidence: Iterable[Evidence]) -> set[str]:
    names: set[str] = set()
    for item in evidence:
        names |= string_leaves(item.data)
    return names


def stated_values(texts: Iterable[str], names: Iterable[str] = ()) -> dict[str, float]:
    """The numbers written in a set of source texts, keyed `stated:n`.

    Text written by a language model is held to these: it may repeat a number it was
    shown (at the same or coarser precision) and nothing else. That is much narrower
    than every value in the evidence, which keeps a made-up figure from passing because
    it happens to equal some unrelated value.
    """
    names = list(names)
    found: dict[str, float] = {}
    for text in texts:
        for mention in extract_numbers(text, names):
            found[f"stated:{len(found)}"] = mention.value
    return found


def check_text(
    text: str,
    values: Mapping[str, float],
    names: Iterable[str] = (),
    *,
    allow_causal: bool = False,
    direction_values: Mapping[str, float] | None = None,
) -> list[GroundingIssue]:
    """Run all three checks on a piece of text.

    `values` are the numbers the text may state. `direction_values` are the signed
    calculated values used to check direction words; they default to `values`.
    """
    names = list(names)
    issues = [
        GroundingIssue(
            "ungrounded_number",
            f"'{mention.text}' does not match any calculated value.",
            mention.text,
        )
        for mention in extract_numbers(text, names)
        if not matching_keys(mention, values)
    ]
    if not allow_causal:
        issues += [
            GroundingIssue(
                "causal_language",
                f"'{phrase}' asserts a cause; the analysis establishes associations only.",
                phrase,
            )
            for phrase in causal_claims(text)
        ]
    issues += [
        GroundingIssue(
            "direction_conflict",
            f"The wording around '{fragment}' contradicts the direction of the calculated change.",
            fragment,
        )
        for fragment in direction_conflicts(
            text, values if direction_values is None else direction_values, names
        )
    ]
    return issues
