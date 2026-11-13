"""Header normalization and type inference.

User data is never changed silently. Anything beyond plain type detection — a
renamed header, a stripped currency symbol, a value that could not be parsed
and became null, an assumed day/month order — is returned as a `Transformation`
and shown to the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from decisense.contracts.dataset import Transformation

PARSE_THRESHOLD = 0.98  # share of non-null values that must parse for a column to change type

_NON_ALNUM = re.compile(r"[^0-9a-zA-Z]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NUMERIC_NOISE = re.compile(r"[\s,$€£₹¥]")
_PLAIN_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_LEADING_ZERO_ID = re.compile(r"^0\d+$")
_ISO_DATE = re.compile(
    r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$"
)
_SLASH_DATE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})(\s+\d{1,2}:\d{2}(:\d{2})?)?$")
_YMD_SLASH_DATE = re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$")
_MONTH_NAME_DATE = re.compile(
    r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b.*\d{2,4}|\d{1,2}\s+"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
)


@dataclass
class NormalizedTable:
    frame: pd.DataFrame
    original_names: dict[str, str]  # normalized name -> header as uploaded
    transformations: list[Transformation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_column_name(raw: object, position: int) -> str:
    text = "" if raw is None else str(raw).strip()
    if not text or text.lower().startswith("unnamed:") or text.lower() == "nan":
        return f"column_{position + 1}"
    text = _CAMEL.sub("_", text)
    name = _NON_ALNUM.sub("_", text).strip("_").lower()
    if not name:
        return f"column_{position + 1}"
    if name[0].isdigit():
        name = f"c_{name}"
    return name[:63]


def normalize_table(frame: pd.DataFrame) -> NormalizedTable:
    transformations: list[Transformation] = []
    warnings: list[str] = []

    # --- headers ------------------------------------------------------------
    new_names: list[str] = []
    original_names: dict[str, str] = {}
    seen: dict[str, int] = {}
    for position, raw in enumerate(frame.columns):
        base = normalize_column_name(raw, position)
        seen[base] = seen.get(base, 0) + 1
        name = base if seen[base] == 1 else f"{base}_{seen[base]}"
        while name in original_names:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        original = str(raw)
        original_names[name] = original
        new_names.append(name)
        if name != original:
            transformations.append(
                Transformation(
                    step="rename_column",
                    column=name,
                    detail=f"Header '{original}' is referred to as '{name}'.",
                )
            )
    frame = frame.copy()
    frame.columns = pd.Index(new_names)

    # --- empty columns and rows ---------------------------------------------
    for name in list(frame.columns):
        if frame[name].isna().all():
            frame = frame.drop(columns=[name])
            transformations.append(
                Transformation(
                    step="drop_empty_column",
                    column=name,
                    detail=f"Column '{original_names[name]}' has no values and was not loaded.",
                )
            )
    empty_rows = int(frame.isna().all(axis=1).sum())
    if empty_rows:
        frame = frame.loc[~frame.isna().all(axis=1)].reset_index(drop=True)
        transformations.append(
            Transformation(
                step="drop_empty_rows",
                detail=f"{empty_rows} completely empty row(s) were not loaded.",
            )
        )

    # --- types --------------------------------------------------------------
    trimmed_columns: list[str] = []
    for name in list(frame.columns):
        series, col_transformations, col_warnings, trimmed = _infer_column(name, frame[name])
        frame[name] = series
        transformations.extend(col_transformations)
        warnings.extend(col_warnings)
        if trimmed:
            trimmed_columns.append(name)
    if trimmed_columns:
        transformations.append(
            Transformation(
                step="trim_whitespace",
                detail="Leading/trailing spaces were removed from text values in: "
                + ", ".join(trimmed_columns)
                + ".",
            )
        )

    return NormalizedTable(
        frame=frame,
        original_names={n: original_names[n] for n in frame.columns},
        transformations=transformations,
        warnings=warnings,
    )


def _infer_column(
    name: str, series: pd.Series
) -> tuple[pd.Series, list[Transformation], list[str], bool]:
    """Return (typed series, transformations, warnings, whitespace_trimmed)."""
    non_null = series.dropna()
    if non_null.empty:
        return series, [], [], False

    inferred = pd.api.types.infer_dtype(non_null, skipna=True)
    if inferred == "boolean":
        return series.astype("boolean"), [], [], False
    if inferred in ("integer", "floating", "mixed-integer-float", "decimal"):
        numeric = pd.to_numeric(series, errors="coerce")
        return _tighten_numeric(numeric), [], [], False
    if inferred in ("datetime", "datetime64", "date"):
        return _strip_timezone(pd.to_datetime(series, errors="coerce")), [], [], False

    # Everything else is treated as text first.
    text = series.astype("string")
    stripped = text.str.strip()
    stripped = stripped.mask(stripped == "", pd.NA)
    trimmed = bool((text.fillna("") != stripped.fillna("")).any())
    values = stripped.dropna()
    if values.empty:
        return stripped, [], [], trimmed

    as_number = _try_numeric(name, stripped, values)
    if as_number is not None:
        numeric, transformations = as_number
        return numeric, transformations, [], trimmed

    as_date = _try_datetime(name, stripped, values)
    if as_date is not None:
        dates, transformations, warnings = as_date
        return dates, transformations, warnings, trimmed

    return stripped, [], [], trimmed


def _tighten_numeric(numeric: pd.Series) -> pd.Series:
    present = numeric.dropna()
    if not present.empty and (present % 1 == 0).all() and present.abs().max() < 2**53:
        return numeric.astype("Int64")
    return numeric.astype("float64")


def _strip_timezone(dates: pd.Series) -> pd.Series:
    if getattr(dates.dt, "tz", None) is not None:
        naive: pd.Series = dates.dt.tz_convert("UTC").dt.tz_localize(None)
        return naive
    return dates


def _try_numeric(
    name: str, stripped: pd.Series, values: pd.Series
) -> tuple[pd.Series, list[Transformation]] | None:
    # Codes such as 00123 or very long digit strings are identifiers, not quantities.
    if values.str.match(_LEADING_ZERO_ID).any() or (values.str.len() >= 16).all():
        return None

    plain = values.str.match(_PLAIN_NUMBER)
    cleaned = stripped
    stripped_symbols = False
    percent = False
    if not plain.all():
        candidate = values.str.replace(_NUMERIC_NOISE, "", regex=True)
        negative_parens = candidate.str.match(r"^\(.*\)$")
        candidate = candidate.mask(negative_parens, "-" + candidate.str.slice(1, -1))
        is_percent = candidate.str.endswith("%")
        candidate = candidate.str.rstrip("%")
        if candidate.str.match(_PLAIN_NUMBER).mean() < PARSE_THRESHOLD:
            return None
        percent = bool(is_percent.mean() >= PARSE_THRESHOLD)
        stripped_symbols = True
        full = stripped.str.replace(_NUMERIC_NOISE, "", regex=True)
        full_parens = full.str.match(r"^\(.*\)$").fillna(False)
        full = full.mask(full_parens, "-" + full.str.slice(1, -1))
        cleaned = full.str.rstrip("%")

    numeric = pd.to_numeric(cleaned, errors="coerce")
    lost = int(numeric.isna().sum() - stripped.isna().sum())
    if len(values) and (len(values) - lost) / len(values) < PARSE_THRESHOLD:
        return None

    transformations: list[Transformation] = []
    if stripped_symbols or lost:
        parts: list[str] = []
        if stripped_symbols:
            parts.append(
                "Currency symbols, thousands separators or percent signs were removed to read "
                "the values as numbers"
                + (" (percentages kept as written, e.g. 12% is 12)." if percent else ".")
            )
        if lost:
            parts.append(
                f"{lost} value(s) could not be read as numbers and are treated as missing."
            )
        transformations.append(
            Transformation(step="coerce_numeric", column=name, detail=" ".join(parts))
        )
    return _tighten_numeric(numeric), transformations


def _try_datetime(
    name: str, stripped: pd.Series, values: pd.Series
) -> tuple[pd.Series, list[Transformation], list[str]] | None:
    warnings: list[str] = []
    if values.str.match(_ISO_DATE).mean() >= PARSE_THRESHOLD:
        parsed = pd.to_datetime(stripped, format="ISO8601", errors="coerce", utc=True)
        parsed = parsed.dt.tz_localize(None)
        assumption = None
    elif values.str.match(_YMD_SLASH_DATE).mean() >= PARSE_THRESHOLD:
        parsed = pd.to_datetime(stripped, format="%Y/%m/%d", errors="coerce")
        assumption = None
    elif values.str.match(_SLASH_DATE).mean() >= PARSE_THRESHOLD:
        parts = values.str.extract(_SLASH_DATE)
        first = pd.to_numeric(parts[0], errors="coerce")
        second = pd.to_numeric(parts[1], errors="coerce")
        if (first > 12).any() and not (second > 12).any():
            dayfirst, assumption = True, "day/month/year"
        elif (second > 12).any() and not (first > 12).any():
            dayfirst, assumption = False, "month/day/year"
        elif (first > 12).any() and (second > 12).any():
            return None  # inconsistent; leave as text
        else:
            dayfirst, assumption = False, "month/day/year"
            warnings.append(
                f"Dates in '{name}' are ambiguous (every day number is 12 or less). They were read "
                "as month/day/year. If the file uses day/month/year, reformat the column as "
                "YYYY-MM-DD and upload again."
            )
        parsed = pd.to_datetime(stripped, dayfirst=dayfirst, errors="coerce", format="mixed")
    elif values.str.contains(_MONTH_NAME_DATE).mean() >= PARSE_THRESHOLD:
        parsed = pd.to_datetime(stripped, errors="coerce", format="mixed")
        assumption = None
    else:
        return None

    lost = int(parsed.isna().sum() - stripped.isna().sum())
    if (len(values) - lost) / len(values) < PARSE_THRESHOLD:
        return None
    detail = "Text values were read as dates"
    detail += f" assuming {assumption} order." if assumption else "."
    if lost:
        detail += f" {lost} value(s) could not be read as dates and are treated as missing."
    return (
        _strip_timezone(parsed),
        [Transformation(step="parse_dates", column=name, detail=detail)],
        warnings,
    )
