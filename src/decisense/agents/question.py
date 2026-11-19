"""Deterministic reading of a question against a dataset.

Nothing here calls a model. It finds which catalog metrics and columns a
question mentions, resolves period phrases against the dates actually in the
data ("last quarter" means the last complete quarter in the dataset, not on the
calendar), classifies the intent, and notices when the question asks about
something the dataset has no data for.

The rule-based planner is built on this. The LLM planner also receives the
resolved periods, because date arithmetic is not something to delegate.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from decisense.common.periods import (
    InvalidPeriodError,
    latest_complete_period,
    month_label,
    parse_period,
    quarter_label,
    quarter_of,
)
from decisense.contracts.analysis import IntentCategory
from decisense.contracts.dataset import ColumnRole, DatasetProfile
from decisense.contracts.tools import Filter

_MONTH_NAMES = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTH_NAMES.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTH_NAMES["sept"] = 9
_MONTH_PATTERN = "|".join(sorted(_MONTH_NAMES, key=len, reverse=True))
_ORDINAL_QUARTER = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "1st": 1,
    "2nd": 2,
    "3rd": 3,
    "4th": 4,
}
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1, "couple": 2, "few": 3,
}  # fmt: skip
_NUMBER = r"(\d{1,3}|" + "|".join(_NUMBER_WORDS) + r")"
_UNIT = r"(day|week|month|quarter|year)s?"


@dataclass
class ParsedQuestion:
    text: str
    category: IntentCategory | None = None
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)
    periods: list[str] = field(default_factory=list)
    comparison_basis: str | None = None  # "year_over_year" when the question asks for it
    horizon: int | None = None
    forecast_grain: str | None = None
    grain: str | None = None
    is_causal: bool = False
    wants_action: bool = False
    missing_concepts: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- periods


def _number(token: str) -> int:
    return int(token) if token.isdigit() else _NUMBER_WORDS[token]


def _latest_quarter(quarter: int, data_end: date) -> str:
    """Most recent occurrence of Qn that has started by the end of the data."""
    start_month = 3 * (quarter - 1) + 1
    year = data_end.year if date(data_end.year, start_month, 1) <= data_end else data_end.year - 1
    return quarter_label(year, quarter)


def _latest_month(month: int, data_end: date) -> str:
    year = data_end.year if date(data_end.year, month, 1) <= data_end else data_end.year - 1
    return month_label(year, month)


def _months_back(anchor: date, months: int) -> date:
    """First day of the month `months` before the month of `anchor`."""
    index = anchor.year * 12 + (anchor.month - 1) - months
    return date(index // 12, index % 12 + 1, 1)


def resolve_periods(text: str, data_start: date, data_end: date) -> tuple[list[str], str | None]:
    """Period labels mentioned in `text`, in order of mention, and the comparison basis if stated.

    Phrases about the future ("next quarter") are left alone; they describe a forecast horizon.
    """
    lowered = text.lower()
    found: list[tuple[int, str]] = []
    taken = [False] * len(lowered)

    def claim(match: re.Match[str], label: str) -> None:
        if any(taken[match.start() : match.end()]):
            return
        for i in range(match.start(), match.end()):
            taken[i] = True
        found.append((match.start(), label))

    def scan(pattern: str, build: object) -> None:
        for match in re.finditer(pattern, lowered):
            label = build(match)  # type: ignore[operator]
            if label:
                claim(match, label)

    # Future phrases are claimed first so their numbers and units are not read as past periods.
    for match in re.finditer(
        rf"\b(?:next|coming|upcoming|following)\s+(?:{_NUMBER}\s+)?{_UNIT}\b", lowered
    ):
        for i in range(match.start(), match.end()):
            taken[i] = True

    scan(r"\b(\d{4})-(\d{2})-(\d{2})\s*(?:\.\.|to|through|until|and)\s*(\d{4})-(\d{2})-(\d{2})\b",
         lambda m: f"{m.group(1)}-{m.group(2)}-{m.group(3)}..{m.group(4)}-{m.group(5)}-{m.group(6)}")  # fmt: skip
    scan(r"\b(\d{4}-\d{2}-\d{2})\b", lambda m: m.group(1))
    scan(
        r"\bq([1-4])\s*(?:of\s+)?(?:fy\s*)?((?:19|20)\d{2})\b",
        lambda m: quarter_label(int(m.group(2)), int(m.group(1))),
    )
    scan(
        r"\b((?:19|20)\d{2})\s*-?\s*q([1-4])\b",
        lambda m: quarter_label(int(m.group(1)), int(m.group(2))),
    )
    scan(
        r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\s+(?:of\s+)?((?:19|20)\d{2})\b",
        lambda m: quarter_label(int(m.group(2)), _ORDINAL_QUARTER[m.group(1)]),
    )
    scan(rf"\b({_MONTH_PATTERN})\.?\s+(?:of\s+)?((?:19|20)\d{{2}})\b",
         lambda m: month_label(int(m.group(2)), _MONTH_NAMES[m.group(1)]))  # fmt: skip
    scan(
        r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])\b",
        lambda m: month_label(int(m.group(1)), int(m.group(2))),
    )

    # Relative phrases, resolved against the data.
    complete_quarter = latest_complete_period("quarter", data_end)
    complete_month = latest_complete_period("month", data_end)
    complete_year = latest_complete_period("year", data_end)
    scan(
        r"\b(?:last|previous|prior|past|latest|most recent)\s+quarter\b", lambda m: complete_quarter
    )
    scan(r"\b(?:this|current)\s+quarter\b", lambda m: quarter_of(data_end))
    scan(r"\b(?:last|previous|prior|past|latest|most recent)\s+month\b", lambda m: complete_month)
    scan(r"\b(?:this|current)\s+month\b", lambda m: month_label(data_end.year, data_end.month))
    scan(r"\b(?:last|previous|prior|past)\s+year\b", lambda m: complete_year)
    scan(
        r"\b(?:this year|current year|year to date|ytd)\b",
        lambda m: f"{date(data_end.year, 1, 1).isoformat()}..{data_end.isoformat()}",
    )

    def trailing(match: re.Match[str]) -> str:
        count, unit = _number(match.group(1)), match.group(2)
        if unit == "day":
            start = data_end - timedelta(days=count - 1)
        elif unit == "week":
            start = data_end - timedelta(days=7 * count - 1)
        elif unit == "month":
            end = parse_period(complete_month).end
            return f"{_months_back(end, count - 1).isoformat()}..{end.isoformat()}"
        elif unit == "quarter":
            end = parse_period(complete_quarter).end
            return f"{_months_back(end, 3 * count - 1).isoformat()}..{end.isoformat()}"
        else:
            end = parse_period(complete_year).end
            return f"{date(end.year - count + 1, 1, 1).isoformat()}..{end.isoformat()}"
        return f"{max(start, data_start).isoformat()}..{data_end.isoformat()}"

    scan(rf"\b(?:last|past|previous|trailing)\s+{_NUMBER}\s+{_UNIT}\b", trailing)

    # Quarter or month named without a year: the most recent one in the data.
    scan(r"\bq([1-4])\b", lambda m: _latest_quarter(int(m.group(1)), data_end))
    scan(
        r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\b",
        lambda m: _latest_quarter(_ORDINAL_QUARTER[m.group(1)], data_end),
    )
    long_months = "|".join(m for m in _MONTH_NAMES if len(m) > 3 and m != "sept")
    scan(rf"\b(?:in|during|for|of|since)\s+({long_months})\b",
         lambda m: _latest_month(_MONTH_NAMES[m.group(1)], data_end))  # fmt: skip
    scan(r"\b((?:19|20)\d{2})\b", lambda m: m.group(1))

    labels: list[str] = []
    for _, label in sorted(found):
        try:
            parse_period(label)
        except InvalidPeriodError:
            continue
        if label not in labels:
            labels.append(label)

    basis = None
    if re.search(
        r"\b(year[- ]over[- ]year|yoy|same (?:period|quarter|month) last year|a year (?:ago|earlier))\b",
        lowered,
    ):
        basis = "year_over_year"
    return labels, basis


def resolve_horizon(text: str) -> tuple[int, str] | None:
    """(number of periods, grain) for a forecast, from phrases like 'next three months'."""
    match = re.search(
        rf"\b(?:next|coming|upcoming|following)\s+(?:{_NUMBER}\s+)?{_UNIT}\b", text.lower()
    )
    if not match:
        return None
    count = _number(match.group(1)) if match.group(1) else 1
    unit = match.group(2)
    if unit == "day":
        return max(1, min(24, round(count / 7))), "week"
    if unit == "week":
        return min(count, 24), "week"
    if unit == "month":
        return min(count, 24), "month"
    if unit == "quarter":
        return min(3 * count, 24), "month"
    return min(12 * count, 24), "month"


def resolve_grain(text: str) -> str | None:
    lowered = text.lower()
    for grain, pattern in (
        ("day", r"\b(daily|day[- ]by[- ]day|each day|per day|days)\b"),
        ("week", r"\b(weekly|week[- ]by[- ]week|each week|per week|weeks)\b"),
        ("month", r"\b(monthly|month[- ]by[- ]month|each month|per month|months)\b"),
        ("quarter", r"\b(quarterly|quarter[- ]by[- ]quarter|each quarter|per quarter|quarters)\b"),
        ("year", r"\b(yearly|annual|annually|each year|per year|years)\b"),
    ):
        if re.search(pattern, lowered):
            return grain
    return None


# --------------------------------------------------------------------------- mentions


def _phrase_pattern(phrase: str) -> str:
    """Whole-word pattern for a phrase, tolerant of a plural on the last word."""
    words = phrase.lower().split()
    last = words[-1]
    if last.endswith("ies"):
        last = re.escape(last[:-3]) + r"(?:y|ies)"
    elif last.endswith("y") and len(last) > 2:
        last = re.escape(last[:-1]) + r"(?:y|ies)"
    elif last.endswith("s") and len(last) > 3:
        last = re.escape(last[:-1]) + r"s?"
    else:
        last = re.escape(last) + r"s?"
    return r"\b" + r"\s+".join([*(re.escape(w) for w in words[:-1]), last]) + r"\b"


def _find(lowered: str, phrases: dict[str, str], taken: list[bool]) -> list[tuple[int, str]]:
    """Match longest phrases first; each stretch of text can belong to one phrase only."""
    hits: list[tuple[int, str]] = []
    for phrase in sorted(phrases, key=len, reverse=True):
        for match in re.finditer(_phrase_pattern(phrase), lowered):
            if any(taken[match.start() : match.end()]):
                continue
            for i in range(match.start(), match.end()):
                taken[i] = True
            hits.append((match.start(), phrases[phrase]))
    return sorted(hits)


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def find_filters(text: str, profile: DatasetProfile, taken: list[bool]) -> list[Filter]:
    """Dimension values named in the question, e.g. 'in the West' -> region = West."""
    owners: dict[str, list[tuple[str, str]]] = {}
    for column in profile.columns:
        if column.role is not ColumnRole.DIMENSION:
            continue
        for value in column.top_values:
            label = value.value.strip()
            if len(label) >= 3 and not label.replace(".", "").isdigit():
                owners.setdefault(label.lower(), []).append((column.name, label))
    lowered = text.lower()
    filters: list[Filter] = []
    for label in sorted(owners, key=len, reverse=True):
        if len(owners[label]) != 1:  # the same label in two columns is ambiguous
            continue
        match = re.search(r"(?<![\w-])" + re.escape(label) + r"(?![\w-])", lowered)
        if match and not any(taken[match.start() : match.end()]):
            for i in range(match.start(), match.end()):
                taken[i] = True
            owner, original = owners[label][0]
            if all(f.column != owner for f in filters):
                filters.append(Filter(column=owner, value=original))
    return filters


def find_metrics(lowered: str, profile: DatasetProfile, taken: list[bool]) -> list[str]:
    phrases: dict[str, str] = {}
    for metric in profile.metrics:
        for phrase in (metric.name.replace("_", " "), metric.label.lower(), *metric.aliases):
            cleaned = re.sub(r"[^a-z0-9 ]", " ", phrase.lower()).strip()
            if cleaned:
                phrases.setdefault(cleaned, metric.name)
    return _unique([name for _, name in _find(lowered, phrases, taken)])


def find_dimensions(lowered: str, profile: DatasetProfile, taken: list[bool]) -> list[str]:
    usable = set(profile.dimensions)
    phrases: dict[str, str] = {}
    for meaning, column in profile.semantic.items():
        if column in usable or meaning == "product":
            phrases.setdefault(meaning, column)
    for name in profile.column_names:
        if name in usable:
            phrases.setdefault(name.replace("_", " "), name)
    return _unique([name for _, name in _find(lowered, phrases, taken)])


# --------------------------------------------------------------------------- concepts

# (label, how the question mentions it, metrics that satisfy it, column-name tokens that satisfy it)
_CONCEPTS: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    ("profit", r"\bprofit(?:s|ability|able)?\b|\bearnings\b|\bnet income\b|\bbottom line\b", ("gross_profit",), ("profit",)),
    ("margin", r"\bmargins?\b", ("gross_margin",), ("margin",)),
    ("cost", r"\bcosts?\b|\bcogs\b|\bexpenses?\b", ("cost",), ("cost", "cogs", "expense", "expenses")),
    ("advertising or marketing spend", r"\badvertis\w*|\bad spend\b|\bads\b|\bmarketing\b|\bcampaigns?\b",
     (), ("ad", "ads", "advert", "advertising", "marketing", "campaign")),
    ("customers", r"\bcustomers?\b|\bclients?\b|\bchurn\w*|\bretention\b", ("customer_count",), ("customer", "client")),
    ("price", r"\bpric(?:e|es|ing)\b|\belasticity\b", ("average_price",), ("price",)),
    ("units sold", r"\bunits?\b|\bquantit(?:y|ies)\b|\bdemand\b", ("units",), ("unit", "units", "qty", "quantity")),
    ("inventory", r"\binventor\w*|\bstockouts?\b|\bout of stock\b", (), ("inventory", "stock")),
    ("customer satisfaction", r"\bsatisfaction\b|\bnps\b|\bcsat\b|\breviews?\b|\bratings?\b",
     (), ("satisfaction", "nps", "csat", "review", "rating")),
    ("employees", r"\bemployees?\b|\bheadcount\b|\bstaff\b|\bsalar(?:y|ies)\b", (), ("employee", "headcount", "staff", "salary")),
    ("competitors", r"\bcompetitors?\b|\bcompetition\b|\bmarket share\b", (), ("competitor", "competitors")),
    ("weather", r"\bweather\b|\btemperatures?\b", (), ("weather", "temperature")),
    ("returns or refunds", r"\brefunds?\b|\bproduct returns\b|\breturn rate\b", (), ("return", "returns", "refund")),
    ("website traffic or conversion", r"\btraffic\b|\bvisitors?\b|\bconversion\b|\bclicks?\b",
     (), ("traffic", "visit", "visits", "visitor", "conversion", "click")),
    ("discounts or promotions", r"\bdiscounts?\b|\bpromotions?\b|\bpromo\b|\bcoupons?\b",
     (), ("discount", "promotion", "promo", "coupon")),
]  # fmt: skip


def find_missing_concepts(text: str, profile: DatasetProfile, filters: list[Filter]) -> list[str]:
    lowered = text.lower()
    for f in filters:  # a product called "Rain Jacket" is not a question about the weather
        lowered = lowered.replace(str(f.value).lower(), " ")
    metric_names = {m.name for m in profile.metrics}
    tokens = {token for name in profile.column_names for token in name.split("_")}
    missing = []
    for label, pattern, metrics, keywords in _CONCEPTS:
        if not re.search(pattern, lowered):
            continue
        if metric_names.intersection(metrics) or tokens.intersection(keywords):
            continue
        missing.append(label)
    return missing


# --------------------------------------------------------------------------- intent

_CAUSAL = re.compile(
    r"\b(caus\w+|because|due to|affect\w*|impact\w*|effect of|influenc\w*|led to|responsible)\b"
)
_ACTION = re.compile(
    r"\b(what should (?:we|i) do|should we|how (?:can|do|should|could) (?:we|i)|recommend\w*|advice|"
    r"suggest\w*|next steps?|action plan|strategy|prioriti[sz]e|focus on|improve|boost|grow)\b"
)
# First match wins, so order encodes precedence.
_INTENTS: list[tuple[IntentCategory, str]] = [
    (IntentCategory.PROFILE, r"\b(describe|summari[sz]e|overview of|what(?:'s| is) in) (?:the|this|my) (?:data|dataset|file)\b|\bdata quality\b|\bmissing values\b|\bwhat columns\b"),
    (IntentCategory.ELASTICITY, r"\belastic\w*|\bprice[- ]sensitiv\w*|\bpric(?:e|es|ing)\b.*\b(demand|affect\w*|impact\w*|effect|units|volume|influenc\w*)\b|\b(demand|units|volume)\b.*\bpric(?:e|es|ing)\b"),
    (IntentCategory.FORECAST, r"\bforecast\w*|\bpredict\w*|\bproject(?:ion|ed)\b|\boutlook\b|\blikely to happen\b|\bexpect(?:ed)?\b.*\b(next|coming|future)\b|\b(?:next|coming|upcoming)\s+(?:\w+\s+)?(?:day|week|month|quarter|year)s?\b.*\b(be|look|happen|revenue|sales)\b|\bwhat will\b"),
    (IntentCategory.SEGMENTATION, r"\bsegment\w*|\brfm\b|\bcohorts?\b|\bcustomers?\b.*\b(valuable|loyal|at risk|concentrat\w*|types?|groups?|best|churn\w*)\b|\b(valuable|loyal|best|top|concentrat\w*)\b.*\bcustomers?\b"),
    (IntentCategory.ANOMALY, r"\banomal\w*|\bunusual\b|\boutliers?\b|\bspikes?\b|\babnormal\b|\birregular\w*|\bstrange\b|\bodd\b|\bunexpected\b"),
    (IntentCategory.ROOT_CAUSE, r"^\s*why\b|\bwhy (?:did|has|have|is|are|was|were)\b|\bwhat (?:caused|drove|explains|is behind|led to)\b|\broot cause\b|\breasons? (?:for|behind)\b|\bresponsible for\b|\bdrivers? of\b|\bcontribut\w+ to\b|\bcaus\w+\b"),
    (IntentCategory.RANKING, r"\bprioriti[sz]\w*|\brank\w*|\btop\s+\d+\b|\bbest\b|\bworst\b|\bweakest\b|\bstrongest\b|\bunderperform\w*|\boutperform\w*|\bbest[- ]selling\b|\bmost profitable\b|\bfocus on\b|\bwhich (?:\w+\s+){0,2}(?:should|perform\w*|are doing)\b"),
    (IntentCategory.RECOMMENDATION, r"\bwhat should (?:we|i) do\b|\bhow (?:can|do|should|could) (?:we|i)\b|\brecommend\w*|\badvice\b|\bnext steps?\b|\baction plan\b"),
    (IntentCategory.COMPARISON, r"\bcompar\w*|\bversus\b|\bvs\.?\b|\bdifference between\b|\bchange(?:d)? (?:from|between|since)\b|\byear[- ]over[- ]year\b|\byoy\b|\bqoq\b|\bquarter[- ]over[- ]quarter\b|\bmonth[- ]over[- ]month\b|\b(?:grow|grew|growth|declin\w+|drop\w*|fall|fell|increase\w*|decrease\w*) (?:in|from|since|between)\b"),
    (IntentCategory.TREND, r"\btrend\w*|\bover time\b|\btrajectory\b|\bhow (?:has|have|is|are) .* (?:chang\w+|evolv\w+|develop\w+|doing|perform\w+)\b|\bgrowing\b|\bdeclining\b|\bhistor(?:y|ical)\b"),
    (IntentCategory.KPI, r"\bwhat (?:is|was|were|are)\b|\bhow (?:much|many)\b|\btotal\b|\baverage\b|\bnumber of\b|\bsum of\b|\bshow me\b|\bgive me\b|\bbreak ?down\b|\bby\b"),
]  # fmt: skip


def classify(text: str) -> IntentCategory | None:
    lowered = text.lower()
    for category, pattern in _INTENTS:
        if re.search(pattern, lowered):
            return category
    return None


def parse_question(text: str, profile: DatasetProfile) -> ParsedQuestion:
    lowered = text.lower()
    taken = [False] * len(lowered)
    parsed = ParsedQuestion(text=text)
    parsed.filters = find_filters(text, profile, taken)
    parsed.metrics = find_metrics(lowered, profile, taken)
    parsed.dimensions = [
        d
        for d in find_dimensions(lowered, profile, taken)
        if all(f.column != d for f in parsed.filters)
    ]
    coverage = profile.date_coverage()
    if coverage is not None:
        parsed.periods, parsed.comparison_basis = resolve_periods(text, *coverage)
    horizon = resolve_horizon(text)
    if horizon:
        parsed.horizon, parsed.forecast_grain = horizon
    parsed.grain = resolve_grain(text)
    parsed.category = classify(text)
    parsed.is_causal = bool(_CAUSAL.search(lowered))
    parsed.wants_action = bool(_ACTION.search(lowered))
    parsed.missing_concepts = find_missing_concepts(text, profile, parsed.filters)
    return parsed
