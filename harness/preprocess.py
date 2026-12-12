#!/usr/bin/env python3
"""Turns one business's raw files into clean Parquet tables and a catalog for the solvers.

Representation may change here; meaning may not, because every split ships its own rulebook.

Applied: title rows, joining split tables, date and number text, removing rows that are not data.
Only offered, never applied: anything a rulebook could decide. Blanks on continuation lines and
year-less dates get companion columns (`__filled`, `__sheet_year`) and exact repeats get a flag, so
the agent chooses after reading the rulebook of its split. Status, revenue and returns are untouched.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import pathlib
import re
import sqlite3
import unicodedata
import warnings

import openpyxl
import pandas as pd

warnings.filterwarnings("ignore")

DATE_NAME = re.compile(r"ngày|ngay|date|thời gian|thoi gian|thoigian|hạn|han_dung|hsd|expiry", re.I)
ID_NAME = re.compile(r"^(mã|ma[_ ]|ma$|id|sđt|sdt|số điện|phone|barcode|code)|_id$", re.I)
NUMBER_TEXT = re.compile(r"^-?(\d{1,3}(,\d{3})+(\.\d+)?|\d{1,3}(\.\d{3})+(,\d+)?|\d+([.,]\d+)?)$")
NUMBER_WITH_UNIT = re.compile(r"^(-?\d[\d.,]*)\s*[^\W\d_][\w ]{0,12}$")
ORDER_KEY = re.compile(r"mã.*(đơn|hóa đơn|hoá đơn|hđ|bill|phiếu)|ma.*(don|hd|bill)|order|invoice|số.*(đơn|hóa đơn|hoá đơn|phiếu)", re.I)
SUMMARY_LABEL = re.compile(r"^\s*(tổng|cộng|total\b|sum\b|ghi chú|chú ý|lưu ý)", re.I)
MIN_PARSED_SHARE = 0.7
LABELS_SHOWN = 15  # Short lists appear in full, so every spelling of a status can be seen.
EXCEL_EPOCH = pd.Timestamp("1899-12-30")


def slug(text):
    text = unicodedata.normalize("NFKD", str(text).replace("đ", "d").replace("Đ", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "table"


def find_header(rows):
    """Index of the first row filled like a header; rows above it are report titles."""
    width = max((sum(v is not None for v in row) for row in rows), default=0)
    for index, row in enumerate(rows):
        if sum(v is not None for v in row) >= max(2, 0.7 * width):
            return index
    return 0


def read_sheet(sheet):
    rows = [tuple(v.strip() if isinstance(v, str) and v.strip() else (None if isinstance(v, str) else v) for v in row)
            for row in sheet.iter_rows(values_only=True)]
    if not rows:
        return None, 0
    header = find_header(rows[:12])
    names, seen = [], {}
    for position, value in enumerate(rows[header]):
        name = str(value).strip() if value is not None else f"unnamed_{position}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}__{seen[name]}")
    width = len(names)
    body = [tuple(row[:width]) + (None,) * (width - len(row)) for row in rows[header + 1:]]
    frame = pd.DataFrame(body, columns=names, dtype=object)
    frame["__source_row"] = range(header + 2, header + 2 + len(frame))
    return frame, header


def read_tables(folder):
    """Yields (file, sheet, frame, title_rows) for every sheet, csv and sqlite table. A file that cannot be read
    (corrupt workbook, empty csv) is reported and skipped; the business keeps its other tables."""
    for path in sorted(folder.iterdir()):
        try:
            yield from list(_read_file(path))
        except Exception as error:
            print(f"{folder.name}/{path.name}: skipped ({type(error).__name__}: {str(error)[:120]})", flush=True)


def _read_csv(path):
    for encoding in ("utf-8-sig", "cp1258", "latin-1"):  # Vietnamese legacy files are often cp1258
        try:
            return pd.read_csv(path, dtype=object, keep_default_na=False, na_values=[""], encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, "no encoding fits")


def _read_file(path):
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for name in book.sheetnames:
            frame, header = read_sheet(book[name])
            if frame is not None:
                yield path.name, name, frame, header
    elif suffix == ".csv":
        frame = _read_csv(path)
        frame["__source_row"] = range(2, 2 + len(frame))
        yield path.name, "", frame, 0
    elif suffix in (".sqlite", ".db", ".sqlite3"):
        with sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True) as connection:
            names = [row[0] for row in connection.execute("select name from sqlite_master where type='table'")]
            for name in names:
                frame = pd.read_sql_query(f'select * from "{name}"', connection).astype(object)
                frame["__source_row"] = range(1, 1 + len(frame))
                yield path.name, name, frame, 0


# An add-on written into an item's cell carries its own price: "Cà phê sữa (M) + Trân châu đen (7.000đ)".
# A plain "+" (an ingredient pair, two items in one cell) is not split.
ADDON = re.compile(r"\s+\+\s+(?=[^+]*\(\s*[\d.,]+\s*(?:đ|k|vnd|đồng)?\s*\)\s*$)", re.I)


def name_key(value):
    """Case-, accent- and space-insensitive form of a label."""
    text = unicodedata.normalize("NFD", str(value).lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn").replace("đ", "d")
    return re.sub(r"[^a-z0-9]", "", text)


def offer_name_keys(frame):
    """Adds `<col>__base` / `<col>__addons` where one item is written several ways or with add-ons.

    `Cà phê sữa (M)`, `Ca phe sua (M)` and `Cà Phê Sữa (m)` are one item spelled three ways, and
    `Cà phê sữa (M) + Trân châu đen (7.000đ)` writes an add-on into the item's cell. `__base` is the
    item before any " + ", in its most common spelling; `__addons` is the rest. The original column is
    kept: how items and add-ons count is for the rulebook.
    """
    notes = []
    data_columns = [c for c in frame.columns if not c.startswith("__") and "__" not in c]
    for column in data_columns:
        note = offer_item_lists(frame, column)
        if note:
            notes.append(note)
    for column in data_columns:
        series = frame[column]
        if series.dtype != object or f"{column}__number" in frame.columns:  # Quantities with units are not names.
            continue
        present = series.dropna().astype(str)
        if len(present) < 50 or present.nunique() < 20:
            continue
        # Names only: values that are mostly letters. Quantities and amounts keep every digit and sign.
        sample = pd.Series(present.unique()[:2000])
        letters = sample.str.count(r"[^\W\d_]") / sample.str.len().clip(lower=1)
        if letters.median() < 0.5:
            continue
        parts = present.str.split(ADDON, n=1, regex=True)
        base = parts.str[0].str.strip()
        addons = parts.str[1]
        keys = base.map(name_key)
        spellings = base.groupby(keys).agg(lambda v: v.value_counts().index[0])
        merged = base.nunique() - keys.nunique()
        with_addons = addons.notna().mean()
        if merged < max(3, 0.05 * base.nunique()) and with_addons < 0.005:
            continue
        frame[f"{column}__base"] = None
        frame.loc[present.index, f"{column}__base"] = keys.map(spellings).values
        frame[f"{column}__addons"] = None
        frame.loc[present.index, f"{column}__addons"] = addons.values
        example = next((v for v in present if ADDON.search(v)), None)
        variants = base.groupby(keys).apply(lambda v: list(v.value_counts().index[:3]))
        variants = variants[variants.map(len) > 1]
        spelled = f"one item is written several ways ({' / '.join(variants.iloc[0])})" if len(variants) else ""
        added = (f"{with_addons:.1%} of cells add something after ' + ' (e.g. {example})") if example else ""
        notes.append(f"`{column}`: {'; '.join(x for x in (spelled, added) if x)}. `{column}__base` is the item with "
                     f"its spelling unified ({base.nunique()} -> {keys.nunique()} distinct) and add-ons removed; "
                     f"`{column}__addons` is what follows ' + '. How each counts is for your rulebook")
    return notes


PLUS = re.compile(r"\s+\+\s+")
LEADING_COUNT = re.compile(r"^\s*(\d+)\s*(?:x\s*)?", re.I)


def offer_item_lists(frame, column):
    """Adds `<col>__items` where a cell lists several items joined by " + ".

    A cell is a list when every part (less a leading count) is also sold alone in the same column:
    `Nokia 105 4G + Xiaomi Redmi Note 14 128GB Đen` is two phones, `Paracetamol + Cafein` is one
    ingredient pair. Structural only: whether each item counts is for the rulebook.
    """
    series = frame[column]
    if series.dtype != object or f"{column}__number" in frame.columns:
        return None
    present = series.dropna().astype(str)
    if len(present) < 50:
        return None
    joined = present[present.str.contains(PLUS)]
    if len(joined) < max(5, 0.005 * len(present)):
        return None
    alone = set(present[~present.str.contains(PLUS)].map(name_key))
    def items(text):
        parts = [p.strip() for p in PLUS.split(text)]
        out = []
        for part in parts:
            match = LEADING_COUNT.match(part)
            count, name = (int(match.group(1)), part[match.end():].strip()) if match else (1, part)
            if name_key(name) not in alone:
                return None
            out.extend([name] * count)
        return out
    lists = joined.map(items)
    listed = lists.dropna()
    if len(listed) < 0.8 * len(joined):
        return None
    frame[f"{column}__items"] = None
    frame.loc[listed.index, f"{column}__items"] = listed.map(lambda v: json.dumps(v, ensure_ascii=False)).values
    return (f"`{column}`: {len(listed)} cells list several items joined by ' + ' (e.g. {listed.index.map(lambda i: present[i])[0]}); "
            f"`{column}__items` gives them as a JSON list (a leading count repeats the item). Each listed item also "
            "appears alone in the column. How each counts is for your rulebook")


def offer_group_values(frame):
    """Adds `<column>__filled` where columns go blank together on a group's continuation lines.

    The original columns stay blank: whether a blank repeats the first line is a rulebook decision.
    A sparse optional column has its own blank pattern, so only blocks that move together qualify.
    """
    columns = [c for c in frame.columns if not c.startswith("__")]
    blanks = frame[columns].isna()
    shares = blanks.mean()
    if not len(columns) or shares.min() > 0.01:
        return [], 0
    blocks = {}
    for column in columns:
        if 0.02 < shares[column] < 0.98:
            blocks.setdefault(blanks[column].values.tobytes(), []).append(column)
    def keyed(block):
        """A group's key (an order code) is mostly distinct where present, wherever its column sits."""
        for column in block:
            present = frame[column].dropna()
            if len(present) and present.astype(str).nunique() >= 0.9 * len(present):
                return True
        return False

    def leading(block):  # The former rule: the block starts the table.
        return columns[0] in block and (len(block) >= 2 or frame[columns[0]].dropna().is_unique)

    # A block anywhere in the table also qualifies when it carries the group's key.
    candidates = [block for block in blocks.values() if leading(block) or (len(block) >= 2 and keyed(block))]
    if candidates:
        block = max(candidates, key=len)
        groups = group_ids(frame, block, columns)
        # Only group-level columns are filled: one value per group (date, customer, order code).
        # Item-level columns (quantity, price) differ inside a group, so their blank lines are other
        # lines of the group, such as a voucher or a shipping fee, and must not inherit them.
        block = [c for c in block if group_level(frame[c], groups)]
        if not block:
            return [], 0
        for column in block:
            frame[f"{column}__filled"] = frame[column].ffill()
        frame["__continuation_line"] = blanks[block[0]].values
        return block, int(blanks[block[0]].sum())
    return [], 0


def group_ids(frame, block, columns):
    """Contiguous group of each line. A group starts where the block's own code is written, else
    where an always-present code column changes. Groups are runs of lines, not code values: a
    return written later under the same order code is a different group."""
    for column in block:
        present = frame[column].dropna()
        if len(present) and present.astype(str).nunique() >= 0.9 * len(present):
            return frame[column].notna().cumsum()
    for column in columns:
        if column in block:
            continue
        series = frame[column]
        if series.notna().mean() < 0.98:
            continue
        text = series.astype(str)
        runs = (text != text.shift()).cumsum()
        count = int(runs.iloc[-1]) if len(runs) else 0
        if 0.02 * len(series) < count < 0.8 * len(series) and text.nunique() >= 0.9 * count:
            return runs
    return frame[block[0]].notna().cumsum()


def normal_value(value):
    if isinstance(value, str):
        text = value.strip()
        date = parse_date(text, 2000)
        if pd.notna(date):
            return f"date:{pd.Timestamp(date):%m-%d}"
        number = number_value(text)
        return f"number:{number}" if number is not None else text.lower()
    if isinstance(value, (int, float)) and 20000 < float(value) < 80000 and float(value).is_integer():
        date = parse_date(value, 2000)
        if pd.notna(date):
            return f"date:{pd.Timestamp(date):%m-%d}"
    return str(value)


def group_level(series, groups):
    """True when the column holds one value per group wherever it is filled in."""
    present = series.notna()
    if not present.any():
        return False
    # Compare meanings, not spellings: 1/5, 45778 and "1 thg 5 2025" are one date.
    values = series[present].map(normal_value)
    distinct = values.groupby(groups[present]).nunique()
    multi = distinct[values.groupby(groups[present]).size() >= 2]
    return not len(multi) or (multi <= 1).mean() >= 0.95


def split_non_data_rows(frame, sheet):
    """Separates repeated headers and report footers, which sit among the data rows."""
    names = {c: str(c).strip().lower() for c in frame.columns if not c.startswith("__")}
    repeated = pd.Series(False, index=frame.index)
    for column, name in names.items():
        repeated |= frame[column].map(lambda v: str(v).strip().lower() == name if v is not None else False)
    footer = pd.Series(False, index=frame.index)
    for column in names:
        if DATE_NAME.search(column):
            present = frame[column].notna()
            texts = frame[column].map(lambda v: isinstance(v, str) and pd.isna(parse_date(v, 2000)) and bool(re.search(r"[^\W\d_]{2}", v)))
            if present.any() and texts[present].mean() < 0.05:
                footer |= texts
    columns = list(names)
    filled = frame[columns].notna().mean(axis=1)
    # Two independent kinds of evidence, since neither covers every layout: arithmetic finds totals
    # whatever their wording, and a summary word finds totals when rows are not in order.
    labelled = pd.Series(False, index=frame.index)
    for column in columns:
        labelled |= frame[column].map(lambda v: isinstance(v, str) and bool(SUMMARY_LABEL.match(v)))
    totals = total_rows(frame, columns, labelled) | ((filled < 0.5) & labelled)
    mask = repeated | footer | totals
    return frame[~mask].reset_index(drop=True), frame[mask].reset_index(drop=True)


def numeric_or_none(value):
    if value is None or (isinstance(value, float) and pd.isna(value)) or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    expanded = shorthand_value(text)
    if expanded is not None:
        return expanded
    return number_value(re.sub(r"\s*(đ|đồng|vnd)$", "", text, flags=re.I))


def total_rows(frame, columns, labelled=None):
    """Rows that add up the rows before them, found by arithmetic rather than by their wording.

    A mostly empty row is a total when one of its amounts is between half of and just over the sum of
    at least three rows of the same column since the previous total, or since the start of the sheet.
    Arithmetic alone must match exactly (within 0.5%): continuation lines of multi-item orders are
    also mostly empty and can land near a sum by chance. When a summary word also marks the row, the
    total may fall below the plain sum, since totals often leave out cancelled lines. One pass with
    running sums, so it stays linear in the number of rows.
    """
    if len(frame) < 4:
        return pd.Series(False, index=frame.index)
    filled = frame[columns].notna().mean(axis=1).to_numpy()
    values = {}
    for column in columns:
        parsed = frame[column].map(numeric_or_none)
        if parsed.notna().mean() > 0.5:
            values[column] = parsed.to_numpy(dtype=float, na_value=float("nan"))
    if not values:
        return pd.Series(False, index=frame.index)
    since_last = {c: [0.0, 0] for c in values}
    since_start = {c: [0.0, 0] for c in values}
    marked = labelled.to_numpy() if labelled is not None else [False] * len(frame)
    # A total's text (Tổng ngày 01/01) is unique; a sale line repeats values such as product names.
    common = pd.Series(False, index=frame.index)
    for column in columns:
        if column in values:
            continue
        counts = frame[column].map(lambda v: v if isinstance(v, str) else None).value_counts()
        frequent = set(counts[counts >= 3].index)
        if frequent:
            common |= frame[column].map(lambda v: v in frequent if isinstance(v, str) else False)
    common = common.to_numpy()
    mask = []
    # A sheet's last few rows are where a footer total sits: there the position is evidence too, and
    # the total may fall below the plain sum (cancelled lines left out) without a summary word.
    footer_zone = max(0, len(frame) - 3)
    for i in range(len(frame)):
        is_total = False
        low = 0.5 if marked[i] else (0.8 if i >= footer_zone else 0.995)
        high = 1.02 if marked[i] or i >= footer_zone else 1.005
        if filled[i] < 0.7 and (marked[i] or not common[i]):
            for column, array in values.items():
                value = array[i]
                if value != value or value == 0:
                    continue
                for total, count in (since_last[column], since_start[column]):
                    if count >= 3 and total > 0 and low <= value / total <= high:
                        is_total = True
                        break
                if is_total:
                    break
        mask.append(is_total)
        if is_total:
            for column in values:
                since_last[column] = [0.0, 0]
            continue
        for column, array in values.items():
            value = array[i]
            if value == value:
                since_last[column][0] += value
                since_last[column][1] += 1
                since_start[column][0] += value
                since_start[column][1] += 1
    return pd.Series(mask, index=frame.index)

def parse_date(value, year):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    if isinstance(value, (dt.datetime, dt.date, pd.Timestamp)):
        return pd.Timestamp(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return EXCEL_EPOCH + pd.to_timedelta(value, unit="D") if 30000 < value < 60000 else pd.NaT
    text = str(value).strip()
    clock = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text)
    extra = pd.Timedelta(hours=int(clock[1]), minutes=int(clock[2]), seconds=int(clock[3] or 0)) if clock else pd.Timedelta(0)
    try:
        if match := re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", text):
            return pd.Timestamp(int(match[1]), int(match[2]), int(match[3])) + extra
        if match := re.match(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text):
            return pd.Timestamp(int(match[3]), int(match[2]), int(match[1])) + extra
        if match := re.match(r"(\d{1,2})\s*thg\s*(\d{1,2})[,\s]+(\d{4})", text):
            return pd.Timestamp(int(match[3]), int(match[2]), int(match[1])) + extra
        if year and (match := re.fullmatch(r"(\d{1,2})[/-](\d{1,2})", text)):
            return pd.Timestamp(year, int(match[2]), int(match[1])) + extra
        if re.fullmatch(r"\d{5}(\.\d+)?", text) and 30000 < float(text) < 60000:
            return EXCEL_EPOCH + pd.to_timedelta(float(text), unit="D")
    except ValueError:
        return pd.NaT
    return pd.NaT


def parse_dates(frame, sheet):
    """Parses dates. A date with no year takes it from the sheet's name, the only place it is written."""
    year_match = re.search(r"20\d{2}", str(sheet))
    year = int(year_match[0]) if year_match else None
    report = {}
    for column in [c for c in frame.columns if not c.startswith("__") and not c.endswith("__raw")]:
        if not DATE_NAME.search(column):
            continue
        present = frame[column].notna()
        if not present.any():
            continue
        parsed = pd.to_datetime(frame[column].map(lambda v: parse_date(v, None)))
        with_sheet_year = pd.to_datetime(frame[column].map(lambda v: parse_date(v, year)))
        best = with_sheet_year[present].notna().mean()
        if best >= MIN_PARSED_SHARE:
            if f"{column}__raw" not in frame:
                frame[f"{column}__raw"] = frame[column]
            # The sheet's name states the year of a date written without one, so this is the date itself.
            added = int(with_sheet_year.notna().sum() - parsed.notna().sum())
            frame[column] = with_sheet_year
            report[column] = {"parsed": round(float(best), 4), "year_from_sheet": added}
    return report


MONEY_SHORTHAND = re.compile(r"^(-?)(\d+(?:[.,]\d+)?)\s*(k|nghìn|ngàn|tr|triệu|tỷ|tỉ)(\d*)\s*(?:đ|đồng|vnd)?$", re.I)
MONEY_SCALE = {"k": 1e3, "nghìn": 1e3, "ngàn": 1e3, "tr": 1e6, "triệu": 1e6, "tỷ": 1e9, "tỉ": 1e9}


def shorthand_value(text):
    """Vietnamese number shorthand: 25k = 25,000; 1,2tr = 1,200,000; 1tr5 = 1,500,000."""
    match = MONEY_SHORTHAND.match(text.strip())
    if not match:
        return None
    sign, whole, unit, tail = match.groups()
    value = float(whole.replace(",", "."))
    if tail:  # The digits after the unit are the next decimal places: 1tr5 is 1.5 million.
        value += float(f"0.{tail}")
    return (-1 if sign else 1) * value * MONEY_SCALE[unit.lower()]


# Off: on train, showing when each label was used nudged agents into over-filtering statuses.
SHOW_LABEL_SPANS = False

SCALE_UNITS = {"", "k", "nghìn", "ngàn", "tr", "triệu", "tỷ", "tỉ", "đ", "đồng", "vnd"}


def unit_of(value):
    """The word written after a number, lower case; empty when there is none."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().lower()
    if MONEY_SHORTHAND.match(text):
        return "k"
    rest = re.sub(r"^-?[\d.,]+\s*", "", text)
    return rest


def looks_like_identifier(texts):
    """Long digit strings that are mostly unique are codes (IMEI, phone, barcode), not quantities."""
    digits = texts.str.replace(r"\D", "", regex=True).str.len()
    return digits.median() >= 9 and texts.nunique() >= 0.5 * len(texts)


def number_value(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if re.fullmatch(r"-?\d{1,3}( \d{3})+", text):  # 350 000: space as thousands separator.
        text = text.replace(" ", "")
    if not NUMBER_TEXT.match(text):
        return None
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", text):  # 1,500.0000
        return float(text.replace(",", ""))
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", text):  # 1.500,50
        return float(text.replace(".", "").replace(",", "."))
    return float(text.replace(",", "."))


def parse_numbers(frame):
    changed = []
    for column in [c for c in frame.columns if not c.startswith("__") and not c.endswith("__raw")]:
        series = frame[column]
        if ID_NAME.search(column) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        present = series.dropna()
        if present.empty:
            continue
        texts = present.map(str)
        if texts.str.fullmatch(r"0\d+").any() or looks_like_identifier(texts):  # Codes, not quantities.
            continue
        values = present.map(number_value)
        if values.notna().mean() >= 0.9:
            if present.map(lambda v: isinstance(v, str)).any() and f"{column}__raw" not in frame:
                frame[f"{column}__raw"] = series
            frame[column] = pd.to_numeric(series.map(number_value))
            changed.append(column)
        elif (values.notna() | present.map(lambda v: bool(NUMBER_WITH_UNIT.match(str(v))))).mean() >= 0.9:
            # Text such as "1 kg": the unit stays in the column, the number is offered beside it.
            def amount(v):
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    return None
                text = str(v).strip()
                expanded = shorthand_value(text)
                return expanded if expanded is not None else number_value(NUMBER_WITH_UNIT.sub(r"\1", text))

            numbers = pd.to_numeric(series.map(amount))
            units = series.map(unit_of)
            if units.dropna().isin(SCALE_UNITS).all():
                # Only scale or currency follows the number (25k, 1tr5, 300.000đ): the value is the number.
                if f"{column}__raw" not in frame:
                    frame[f"{column}__raw"] = series
                frame[column] = numbers
            else:
                # A real unit of measure (ly, bao, kg) belongs to the value: keep it visible.
                frame[f"{column}__number"] = numbers
                frame[f"{column}__unit"] = units
            changed.append(column)
    return changed


def clean(frame, sheet):
    frame = frame.dropna(how="all", subset=[c for c in frame.columns if not c.startswith("__")])
    frame = frame.loc[:, [c for c in frame.columns if c.startswith("__") or frame[c].notna().any()]].reset_index(drop=True)
    frame, excluded = split_non_data_rows(frame, sheet)
    data_columns = [c for c in frame.columns if not c.startswith("__")]
    filled, filled_rows = offer_group_values(frame)
    # Identical lines can only be called repeats inside a recorded order: without an order key they may
    # be separate sales, and that reading belongs to the rulebook.
    compared = [f"{c}__filled" if c in filled else c for c in data_columns]
    # The order key is found from the data's structure (codes with digits, lines in contiguous runs),
    # so a column named just `HĐ` counts as well as `Mã đơn hàng`; the name list is only a fallback.
    keyed = any(ORDER_KEY.search(column) for column in data_columns) or order_key(frame, compared) is not None
    if keyed:
        frame["__repeat_of_earlier_row"] = frame.duplicated(subset=compared, keep="first")
    dates = parse_dates(frame, sheet)
    numbers = parse_numbers(frame)
    return frame, excluded, {"filled_columns": filled, "filled_rows": filled_rows, "dates": dates, "numbers": numbers}


def stringify(frame):
    """Parquet needs one type per column; mixed text columns stay as text."""
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda v: None if pd.isna(v) else str(v))
    return frame


def describe(name, frame, sources, notes):
    dated = [c for c in frame.columns if not c.startswith("__") and not c.endswith(("__raw", "__filled"))
             and pd.api.types.is_datetime64_any_dtype(frame[c])]
    date_column = max(dated, key=lambda c: frame[c].notna().sum()) if dated else None
    lines = [f"### {name}  ({len(frame)} rows)", f"from: {', '.join(sorted(sources)[:6])}{' ...' if len(sources) > 6 else ''}"]
    for column in frame.columns:
        if column.startswith("__") or column.endswith(("__raw", "__filled", "__sheet_year", "__number", "__unit")):
            continue
        series = frame[column]
        blank = series.isna().mean()
        if pd.api.types.is_datetime64_any_dtype(series):
            info = f"date {series.min():%Y-%m-%d}..{series.max():%Y-%m-%d}" if series.notna().any() else "date"
        elif pd.api.types.is_numeric_dtype(series):
            info = f"number {series.min():g}..{series.max():g}" if series.notna().any() else "number"
        else:
            distinct = series.dropna().unique()
            wordy = pd.Series(distinct).astype(str).str.contains(r"[^\W\d_]{2}").mean() > 0.8
            if SHOW_LABEL_SPANS and len(distinct) <= LABELS_SHOWN and date_column is not None and wordy:
                # When each label was used: a vocabulary that changes over time becomes visible.
                spans = frame.groupby(column)[date_column].agg(["min", "max", "size"])
                sample = ", ".join(
                    f"{str(v)[:24]} ({spans.loc[v, 'min']:%Y-%m-%d}..{spans.loc[v, 'max']:%Y-%m-%d}, {spans.loc[v, 'size']} rows)"
                    if v in spans.index and pd.notna(spans.loc[v, "min"]) else str(v)[:24]
                    for v in distinct
                )
            else:
                shown = distinct if len(distinct) <= LABELS_SHOWN else distinct[:4]
                sample = ", ".join(str(v)[:24] for v in shown)
            info = f"text, {len(distinct)} distinct: {sample}"
        extras = [c for c in (f"{column}__filled", f"{column}__sheet_year", f"{column}__number", f"{column}__unit") if c in frame.columns]
        hint = f", see {' and '.join(extras)}" if extras else ""
        lines.append(f"- {column}: {info}" + (f"; {blank:.0%} blank{hint}" if blank > 0.005 else hint))
    repeated = order_level_note(frame)
    non_items = non_item_note(frame)
    lines += [f"note: {note}" for note in notes + [n for n in (repeated, non_items) if n]]
    return "\n".join(lines)


def non_item_note(frame):
    """Names lines that carry an amount but none of the quantity or unit price other lines carry.

    Discounts, vouchers, shipping fees or points written as lines of an order are not item lines,
    and a sum over every line mixes them in. Which of them count is for the rulebook to say.
    """
    columns = [c for c in frame.columns if not c.startswith("__") and not c.endswith(("__raw", "__filled", "__sheet_year", "__number", "__unit"))]
    if len(frame) < 50:
        return None
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(frame[c])]
    # Order-level columns blank on continuation lines (they have a filled copy) say nothing here.
    usual = [c for c in numeric if frame[c].notna().mean() >= 0.5 and f"{c}__filled" not in frame.columns]
    if len(usual) < 2:
        return None
    blank = frame[usual].isna()
    # Lines with at least one amount but at least two of the usual numeric cells missing.
    odd = (blank.sum(axis=1) >= 2) & (blank.sum(axis=1) < len(usual))
    if odd.mean() < 0.01:
        return None
    present = [c for c in usual if frame.loc[odd, c].notna().mean() > 0.9]
    missing = [c for c in usual if frame.loc[odd, c].isna().mean() > 0.9]
    if not present or len(missing) < 2:
        return None
    labels = None
    for column in columns:
        values = frame.loc[odd, column]
        if not pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_datetime64_any_dtype(values) \
                and values.notna().mean() > 0.9 and 1 <= values.nunique() <= 20:
            labels = values.value_counts().head(6)
            label_column = column
            break
    named = (f"; their `{label_column}` is " + ", ".join(f"{k} ({v})" for k, v in labels.items())) if labels is not None else ""
    return (f"{int(odd.sum())} lines have {', '.join(present)} but no {', '.join(missing)}{named}. They are not item "
            "lines (a discount, fee or similar written as a line): a sum over every line mixes them in, "
            "so decide from your rulebook which of them count")


def code_shape(value):
    return re.sub(r"[^\W\d_]", "A", re.sub(r"\d", "9", str(value).strip()))


def shape_outliers(frame):
    """Rows whose order code does not look like the table's codes and that have no date: summary rows.

    A total written into the code column (`tổng 01/07`, `Cộng tháng 06/2025` where every order says
    `ORD000123`) is not an order. Found by the code's shape and the missing date, not by any word.
    """
    columns = [c for c in frame.columns if not c.startswith("__") and "__" not in c]
    dates = [c for c in columns if pd.api.types.is_datetime64_any_dtype(frame[c]) and frame[c].notna().mean() > 0.9]
    if not dates or len(frame) < 50:
        return pd.Series(False, index=frame.index)
    for column in columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series) or series.notna().mean() < 0.9:
            continue
        shapes = series.dropna().map(code_shape)
        common = shapes.value_counts()
        if not len(common) or common.iloc[0] < 0.9 * len(shapes) or not re.search(r"9", common.index[0]):
            continue
        odd = series.notna() & (series.map(code_shape) != common.index[0]) & frame[dates[0]].isna()
        if 0 < odd.sum() < 0.1 * len(frame):
            return odd
    return pd.Series(False, index=frame.index)


def order_key(frame, columns):
    """A code column whose lines come in contiguous runs, one run per code: an order code."""
    best = None
    for column in columns:
        series = frame[column]
        if series.notna().mean() < 0.98 or pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        text = series.astype(str)
        runs = int((text != text.shift()).sum())
        distinct = text.nunique()
        if not (0.05 * len(text) < distinct < 0.9 * len(text)):
            continue
        sample = pd.Series(text.unique()[:2000])
        if sample.str.contains(r"\d").mean() < 0.9:  # Codes carry digits (ORD000001, PN00012); units do not.
            continue
        if runs <= 1.05 * distinct and (best is None or distinct > best[1]):
            best = (column, distinct)
    return best[0] if best else None


def order_level_note(frame):
    """Names the amounts repeated on every line of an order, which a sum over lines counts many times."""
    columns = [c for c in frame.columns if not c.startswith("__") and not c.endswith(("__raw", "__filled", "__sheet_year", "__number", "__unit"))]
    if len(frame) < 50:
        return None
    # Filled copies repeat a group's first-line value on every line, so they are exactly the columns a
    # sum over lines can count many times; a filled order code also serves as the key.
    filled = [c for c in frame.columns if c.endswith("__filled")]
    columns = columns + filled
    key = order_key(frame, columns)
    if key is None:
        return None
    text = frame[key].astype(str)
    groups = (text != text.shift()).cumsum()
    sizes = groups.map(groups.value_counts())
    if (sizes >= 2).mean() < 0.1:
        return None
    multi = sizes >= 2
    per_order, per_line = [], []
    for column in columns:
        series = frame[column]
        if column == key or not pd.api.types.is_numeric_dtype(series) or series[multi].notna().mean() < 0.9:
            continue
        values = series[multi].round(6)
        # Judge only orders where the column says something: a column that is mostly 0 (returned
        # quantity) is trivially equal across the lines of an order.
        common = values.mode().iloc[0] if values.notna().any() else None
        informative = groups[multi][values.ne(common)].unique()
        if len(informative) < 20:
            continue
        chosen = groups[multi].isin(informative)
        same = values[chosen].astype(str).groupby(groups[multi][chosen]).nunique()
        (per_order if (same <= 1).mean() >= 0.98 else per_line).append(column)
    if not per_order or not per_line:
        return None
    average = len(frame) / text.nunique()
    return (f"`{key}` groups the lines of one order ({average:.1f} lines on average). "
            f"{', '.join(per_order[:8])} repeat the order's value on every line of it: a sum over lines counts each "
            f"order once per line, so take them once per order. Per-line amounts: {', '.join(per_line[:8])}")


def process_business(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    groups, report = {}, {"titles": 0, "sheets": 0, "tables": {}, "failed_dates": {}}
    for file, sheet, frame, header in read_tables(folder):
        report["sheets"] += 1
        report["titles"] += header > 0
        frame, excluded, info = clean(frame, sheet)
        frame["__source_file"], frame["__source_sheet"] = file, sheet
        excluded["__source_file"], excluded["__source_sheet"] = file, sheet
        key = tuple(sorted(c for c in frame.columns if not c.startswith("__") and not c.endswith(("__raw", "__filled", "__sheet_year", "__number", "__unit"))))
        groups.setdefault(key, []).append((file, sheet, frame, info, excluded))

    used, catalog = set(), []
    for members in groups.values():
        file, sheet = members[0][:2]
        name = slug(pathlib.Path(file).stem if len({m[1] for m in members}) > 1 or not sheet or sheet.lower().startswith("sheet") else sheet)
        name = re.sub(r"_(\d+|20\d{2})$", "", name)
        while name in used:
            name += "_x"
        used.add(name)
        table = pd.concat([m[2] for m in members], ignore_index=True)
        summary = shape_outliers(table)
        moved = table[summary]
        table = table[~summary].reset_index(drop=True)
        name_notes = offer_name_keys(table)  # On the joined table: one spelling per item across sheets.
        table = stringify(table)
        table.to_parquet(out / f"{name}.parquet", index=False)
        notes = list(name_notes)
        excluded = pd.concat([m[4] for m in members] + ([moved.astype(object)] if len(moved) else []), ignore_index=True)
        if len(excluded):
            stringify(excluded.astype(object)).to_parquet(out / f"{name}__excluded.parquet", index=False)
            notes.append(f"{len(excluded)} repeated-header or footer rows moved to {name}__excluded")
        sources = {f"{m[0]}:{m[1]}" if m[1] else m[0] for m in members}
        if len(members) > 1:
            notes.append(f"joined from {len(members)} sheets or files; __source_file and __source_sheet say which")
        filled = sum(m[3]["filled_rows"] for m in members)
        if filled:
            columns = sorted({c for m in members for c in m[3]["filled_columns"]})
            notes.append(
                f"{filled} continuation lines have {', '.join(columns)} blank, as in the file. Each has a "
                "`__filled` column repeating the group's first line; use it only if your rulebook says so"
            )
        rate = {}
        for member in members:
            for column, value in member[3]["dates"].items():
                rate[column] = min(rate.get(column, 1), value["parsed"])
        bad = {c: v for c, v in rate.items() if v < 0.999}
        if bad:
            notes.append(f"some dates could not be parsed, see __raw columns: {bad}")
            report["failed_dates"][name] = bad
        from_sheet = sum(v.get("year_from_sheet", 0) for m in members for v in m[3]["dates"].values())
        if from_sheet:
            notes.append(f"{from_sheet} dates written without a year took it from their sheet's name")
        repeats = int(table["__repeat_of_earlier_row"].sum()) if "__repeat_of_earlier_row" in table else 0
        if repeats:
            notes.append(f"{repeats} rows repeat an earlier row of the same order; __repeat_of_earlier_row marks them and nothing was removed. Whether they count is for your rulebook")
        catalog.append(describe(name, table, sources, notes))
        report["tables"][name] = {"rows": len(table), "members": len(members), "filled": filled, "repeats": repeats}
    header = (
        "Tables loaded from the raw files. Only representation changed: dates and numbers are typed "
        "(original text in `<column>__raw`), split tables are joined, non-data rows are set aside. "
        "No business rule was applied: decide statuses, returns, duplicates, blanks and every other "
        "rule yourself from the rulebook. __source_file, __source_sheet and __source_row trace each row."
    )
    (out / "catalog.md").write_text(header + "\n\n" + "\n\n".join(catalog), encoding="utf8")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    return folder.name, report


def process_split(split, cache, workers=16):
    """Preprocesses every business folder; one that fails (a malformed file) is reported and skipped, so the other
    businesses keep their tables and that business's attempts read its raw files."""
    folders = sorted(p for p in (split / "data").iterdir() if p.is_dir())
    pending = [f for f in folders if not (cache / f.name / "catalog.md").exists()]
    results = []
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(process_business, f, cache / f.name): f for f in pending}
        for future in cf.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                print(f"preprocessing {futures[future].name} failed ({type(error).__name__}: {error}); "
                      "its attempts read the raw files", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("--cache", required=True)
    options = parser.parse_args()
    for name, report in process_split(pathlib.Path(options.split), pathlib.Path(options.cache)):
        tables = report["tables"]
        print(name, "tables", len(tables), "rows", sum(t["rows"] for t in tables.values()),
              "filled", sum(t["filled"] for t in tables.values()), "bad_dates", report["failed_dates"] or "")
