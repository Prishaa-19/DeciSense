"""File validation and parsing for CSV and XLSX uploads.

Nothing here trusts the client: the type is decided from the bytes as well as
the extension, sizes are bounded, and every failure becomes an
`UploadRejectedError` with a message a business user can act on.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Literal

import pandas as pd

from decisense.common.errors import UploadRejectedError, UploadTooLargeError

FileType = Literal["csv", "xlsx"]
MAX_XLSX_EXPANDED_BYTES = 1024 * 1024 * 1024  # 1 GB of XML is far beyond any real sheet
MAX_XLSX_MEMBERS = 10_000
MAX_XLSX_RATIO = 1000  # real spreadsheets compress around 10-30x

_XLSX_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # legacy .xls
_DELIMITERS = [",", ";", "\t", "|"]
_NA_VALUES = [
    "",
    "NA",
    "N/A",
    "n/a",
    "na",
    "NULL",
    "null",
    "None",
    "none",
    "NaN",
    "nan",
    "-",
    "#N/A",
]


@dataclass
class ParsedFile:
    frame: pd.DataFrame
    file_type: FileType
    notes: list[str] = field(default_factory=list)


def detect_file_type(filename: str, data: bytes) -> FileType:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise UploadRejectedError(
            "Unsupported file type. Upload a .csv or .xlsx file.", details={"extension": suffix}
        )
    if not data:
        raise UploadRejectedError("The file is empty.")
    if data[:4] == _OLE_MAGIC:
        raise UploadRejectedError(
            "This looks like a legacy .xls workbook. Save it as .xlsx or .csv and upload again."
        )
    looks_like_zip = data[:4] == _XLSX_MAGIC
    if suffix == ".xlsx":
        if not looks_like_zip:
            raise UploadRejectedError(
                "The file has an .xlsx extension but is not an Excel workbook."
            )
        return "xlsx"
    if looks_like_zip:
        raise UploadRejectedError("The file has a .csv extension but is not a text file.")
    if b"\x00" in data[:4096]:
        raise UploadRejectedError("The file has a .csv extension but contains binary data.")
    return "csv"


def parse_file(
    filename: str,
    data: bytes,
    *,
    max_bytes: int,
    max_rows: int,
    max_columns: int,
) -> ParsedFile:
    if len(data) > max_bytes:
        raise UploadTooLargeError(
            f"The file is larger than the {max_bytes // (1024 * 1024)} MB limit.",
            details={"size_bytes": len(data), "limit_bytes": max_bytes},
        )
    file_type = detect_file_type(filename, data)
    parsed = _parse_csv(data) if file_type == "csv" else _parse_xlsx(data)

    frame = parsed.frame
    if frame.shape[1] == 0:
        raise UploadRejectedError("No columns were found in the file.")
    if frame.shape[1] > max_columns:
        raise UploadRejectedError(
            f"The file has {frame.shape[1]} columns; the limit is {max_columns}."
        )
    if frame.shape[0] == 0:
        raise UploadRejectedError("The file has a header row but no data rows.")
    if frame.shape[0] > max_rows:
        raise UploadRejectedError(
            f"The file has {frame.shape[0]:,} rows; the limit is {max_rows:,}."
        )
    return parsed


def _decode(data: bytes) -> tuple[str, str]:
    # UTF-16 is only attempted when a byte-order mark says so: almost any byte
    # sequence "decodes" as UTF-16, so trying it blindly would produce garbage.
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeError:
            pass
    try:
        return data.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeError:
        pass
    # cp1252 is the usual culprit for spreadsheets exported on Windows; latin-1 never fails.
    try:
        return data.decode("cp1252"), "cp1252"
    except UnicodeError:
        return data.decode("latin-1"), "latin-1"


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(_DELIMITERS)).delimiter
    except csv.Error:
        header = text.splitlines()[0] if text else ""
        counts = {d: header.count(d) for d in _DELIMITERS}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] > 0 else ","


def _parse_csv(data: bytes) -> ParsedFile:
    text, encoding = _decode(data)
    if not text.strip():
        raise UploadRejectedError("The file is empty.")
    delimiter = _sniff_delimiter(text)
    notes: list[str] = []
    if encoding not in ("utf-8-sig",):
        notes.append(f"File was not UTF-8; decoded as {encoding}.")
    if delimiter != ",":
        shown = {"\t": "tab", ";": "semicolon", "|": "pipe"}.get(delimiter, delimiter)
        notes.append(f"Detected {shown} as the column delimiter.")
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            dtype=str,
            keep_default_na=False,
            na_values=_NA_VALUES,
            skip_blank_lines=True,
            on_bad_lines="error",
        )
    except pd.errors.EmptyDataError as exc:
        raise UploadRejectedError("The file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise UploadRejectedError(
            "The CSV file is malformed: rows do not all have the same number of columns.",
            details={"parser_message": str(exc)[:300]},
        ) from exc
    return ParsedFile(frame=frame, file_type="csv", notes=notes)


def _check_expansion(data: bytes) -> None:
    """Refuse a workbook that would expand to far more than its upload size (a 'zip bomb')."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise UploadRejectedError(
            "The Excel workbook could not be read. It may be corrupted or password-protected."
        ) from exc
    expanded = sum(m.file_size for m in members)
    if len(members) > MAX_XLSX_MEMBERS or expanded > MAX_XLSX_EXPANDED_BYTES:
        raise UploadRejectedError(
            "The workbook expands to an unreasonably large size and was not loaded. "
            "Save it as CSV and upload again.",
            details={"expanded_bytes": expanded, "members": len(members)},
        )
    for member in members:
        if member.compress_size and member.file_size / member.compress_size > MAX_XLSX_RATIO:
            raise UploadRejectedError(
                "The workbook contains a part with an implausible compression ratio and was not "
                "loaded. Save it as CSV and upload again."
            )


def _parse_xlsx(data: bytes) -> ParsedFile:
    notes: list[str] = []
    _check_expansion(data)
    try:
        with pd.ExcelFile(io.BytesIO(data), engine="openpyxl") as workbook:
            sheets = workbook.sheet_names
            if not sheets:
                raise UploadRejectedError("The workbook has no sheets.")
            sheet = sheets[0]
            if len(sheets) > 1:
                notes.append(
                    f"The workbook has {len(sheets)} sheets; only the first ('{sheet}') was loaded."
                )
            frame = workbook.parse(sheet, dtype=object)
    except UploadRejectedError:
        raise
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
        raise UploadRejectedError(
            "The Excel workbook could not be read. It may be corrupted or password-protected.",
            details={"reader_message": str(exc)[:300]},
        ) from exc
    return ParsedFile(frame=frame, file_type="xlsx", notes=notes)
