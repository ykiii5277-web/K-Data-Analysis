import codecs
import csv
import hashlib
import io
import zipfile
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 200_000
MAX_COLS = 150

EXCEL_ENGINES = {".xlsx": "openpyxl", ".xls": "xlrd"}
TEXT_SUFFIXES = (".csv", ".tsv", ".tab", ".txt")
STATISTICAL_READERS = {".sav": "read_sav", ".zsav": "read_sav", ".dta": "read_dta",
                       ".sas7bdat": "read_sas7bdat", ".xpt": "read_xport"}
IMPORT_SUFFIXES = (*EXCEL_ENGINES, *TEXT_SUFFIXES, *STATISTICAL_READERS)
IMPORT_FILTER = (
    "支持的数据文件 (" + " ".join("*" + suffix for suffix in IMPORT_SUFFIXES) + ");;"
    "Excel (*.xlsx *.xls);;分隔文本 (*.csv *.tsv *.tab *.txt);;"
    "SPSS (*.sav *.zsav);;Stata (*.dta);;SAS (*.sas7bdat *.xpt)"
)


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not len(df.columns):
        raise ValueError("表格为空，请检查工作表和表头行。")
    if len(df) > MAX_ROWS or len(df.columns) > MAX_COLS:
        raise ValueError(f"首版最多支持 {MAX_ROWS:,} 行、{MAX_COLS} 列。")
    df = df.copy()
    names = [str(c).strip() for c in df.columns]
    if any(not c or c.startswith("Unnamed:") for c in names):
        raise ValueError("存在空白字段名，请为所有列填写唯一表头。")
    if len(set(names)) != len(names):
        raise ValueError("字段名重复（含去除首尾空格后重名），请先修正。")
    df.columns = names
    return df


def _check_headers(values):
    headers = ["" if pd.isna(x) else str(x).strip() for x in values]
    if not headers or any(not x for x in headers) or len(headers) != len(set(headers)):
        raise ValueError("表头存在空白或重复名称，请先修正后上传。")


def _excel_book(content, suffix):
    if suffix == ".xlsx":
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 150 * 1024 * 1024:
                raise ValueError("Excel 解压后的体积过大，请拆分工作簿。")
    return pd.ExcelFile(io.BytesIO(content), engine=EXCEL_ENGINES[suffix])


def excel_sheets(content: bytes, suffix: str = ".xlsx") -> list[str]:
    check_import_size(len(content))
    with _excel_book(content, suffix) as book:
        return book.sheet_names


def check_import_size(size):
    if size == 0:
        raise ValueError("文件为空。")
    if size > MAX_BYTES:
        raise ValueError("文件超过 20 MB，请拆分后上传。")


def _decode_text(content, encoding):
    if encoding != "自动":
        encodings = [encoding]
    elif content.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encodings = ["utf-32"]
    elif content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ["utf-16"]
    else:
        encodings = ["utf-8-sig", "gb18030"]
    for candidate in encodings:
        try:
            text = content.decode(candidate)
        except UnicodeError:
            continue
        if "\x00" not in text:
            return text
    raise ValueError("无法识别文本编码。请重新选择编码，或将文件另存为 UTF-8。")


def _text_separator(text, suffix):
    if suffix in {".tsv", ".tab"}:
        return "\t"
    sample = text[:65536]
    delimiters = ",;\t|"
    # Ignore an incomplete trailing record in large files.
    if len(text) > 65536 and "\n" in sample:
        sample = sample.rsplit("\n", 1)[0]
    sample = sample.strip("\r\n")
    try:
        return csv.Sniffer().sniff(sample, delimiters=delimiters).delimiter
    except csv.Error:
        first_line = next((line for line in sample.splitlines() if line.strip()), "")
        choices = [char for char in delimiters if len(next(csv.reader([first_line], delimiter=char))) > 1]
        if len(choices) == 1:
            return choices[0]
        if suffix == ".txt" and not choices:
            return "\x1f"
        return ","


def _read_text_table(content, suffix, encoding, separator, has_header):
    text = _decode_text(content, encoding)
    if not text.strip():
        raise ValueError("文件为空。")
    sep = _text_separator(text, suffix) if separator == "自动" else separator
    # Treat each line as a complete field when the user chooses plain text.
    options = {"quoting": csv.QUOTE_NONE} if sep == "\x1f" else {}
    if has_header:
        header = pd.read_csv(io.StringIO(text), sep=sep, header=None, nrows=1,
                             keep_default_na=False, dtype=str, **options)
        _check_headers(header.iloc[0].tolist() if not header.empty else [])
    frame = pd.read_csv(io.StringIO(text), sep=sep, header=0 if has_header else None,
                        nrows=MAX_ROWS + 1, **options)
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("数据行的字段数多于表头，请核对分隔符或首行设置。")
    if not has_header:
        frame.columns = [f"变量 {i}" for i in range(1, len(frame.columns) + 1)]
    return frame


def _read_statistical_table(content, suffix):
    import pyreadstat

    reader = getattr(pyreadstat, STATISTICAL_READERS[suffix])
    try:
        _, layout = reader(io.BytesIO(content), metadataonly=True)
        if (layout.number_rows or 0) > MAX_ROWS or layout.number_columns > MAX_COLS:
            raise ValueError(f"最多支持 {MAX_ROWS:,} 行、{MAX_COLS} 列。")
        data, metadata = reader(io.BytesIO(content), row_limit=MAX_ROWS + 1, dates_as_pandas_datetime=True)
    except pyreadstat.PyreadstatError as exc:
        raise ValueError(f"无法读取 {suffix} 数据文件。请核对文件格式和导出设置。\n{exc}") from exc
    fields = data.columns
    frame = validate_frame(_normalize_clock_times(data))
    codebook = {}
    for original, name in zip(fields, frame.columns):
        label = metadata.column_names_to_labels.get(original) or name
        values = metadata.variable_value_labels.get(original, {})
        measurement = metadata.variable_measure.get(original)
        info = {"label": label, "value_labels": {str(code): str(value) for code, value in values.items()}}
        if pd.api.types.is_datetime64_any_dtype(frame[name]):
            level, answer_kind = "日期时间", "单值"
        elif measurement == "ordinal":
            level, answer_kind = "定序", "单选"
        elif measurement == "scale" and is_numeric_dtype(frame[name]):
            level, answer_kind = "连续", "单值"
        elif measurement == "nominal" or values:
            level, answer_kind = "定类", "单选"
        else:
            codebook[name] = info
            continue
        info.update(level=level, answer_kind=answer_kind, level_manual=True, answer_kind_manual=True)
        if values and answer_kind == "单选":
            info["survey_encoding"] = True
        codebook[name] = info
    return frame, codebook


def _normalize_clock_times(frame):
    # JSON snapshots store time-only cells as text. Calendar dates keep their datetime dtype.
    for name in frame.select_dtypes(include="object"):
        values = frame[name]
        clock = values.map(lambda value: isinstance(value, time))
        if clock.any():
            frame[name] = values.mask(clock, values[clock].map(time.isoformat))
    return frame


def read_dataset(content: bytes, filename: str, sheet: str | int = 0, encoding: str = "自动",
                 separator: str = "自动", *, has_header=True):
    """Read an import and keep the file's variable dictionary where available."""
    check_import_size(len(content))
    suffix = Path(filename).suffix.lower()
    if suffix in EXCEL_ENGINES:
        with _excel_book(content, suffix) as book:
            header = pd.read_excel(book, sheet_name=sheet, header=None, nrows=1)
            _check_headers(header.iloc[0].tolist() if not header.empty else [])
            frame = pd.read_excel(book, sheet_name=sheet, nrows=MAX_ROWS + 1)
    elif suffix in TEXT_SUFFIXES:
        frame = _read_text_table(content, suffix, encoding, separator, has_header)
    elif suffix in STATISTICAL_READERS:
        return _read_statistical_table(content, suffix)
    else:
        raise ValueError("不支持这种文件格式。请选择 Excel、分隔文本、SPSS、Stata 或 SAS 数据文件。")
    return validate_frame(_normalize_clock_times(frame)), {}


def read_table(content: bytes, filename: str, sheet: str | int = 0,
               encoding: str = "自动", separator: str = "自动") -> pd.DataFrame:
    frame, _ = read_dataset(content, filename, sheet, encoding, separator)
    return frame


def numeric_columns(df):
    return [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


def profile_data(df: pd.DataFrame) -> dict:
    fields = []
    for c in df.columns:
        s = df[c]
        numeric = c in numeric_columns(df)
        inf = int(np.isinf(s.dropna().astype(float)).sum()) if numeric else 0
        flagged = 0
        if numeric:
            valid = s.replace([np.inf, -np.inf], np.nan).dropna()
            if len(valid) >= 4:
                q1, q3 = valid.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0:
                    flagged = int(((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)).sum())
        hint = ""
        if not numeric and not s.dropna().empty:
            converted = pd.to_numeric(s.dropna(), errors="coerce")
            if converted.notna().mean() > .8:
                hint = "多数值像数字，但当前为文本；请检查单位、符号和编码"
        fields.append({"字段": c, "类型": str(s.dtype), "非空数": int(s.notna().sum()),
                       "缺失比例": float(s.isna().mean()), "唯一值": int(s.nunique()),
                       "非有限值": inf, "IQR异常提示数": flagged, "提示": hint})
    return {"rows": len(df), "columns": len(df.columns),
            "duplicates": int(df.duplicated().sum()), "missing_cells": int(df.isna().sum().sum()),
            "fields": fields}


def schema_for_model(df):
    # Deliberately no cell values, category labels, sample IDs or raw rows.
    return {"rows": len(df), "fields": [
        {"name": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum()),
         "unique_count": int(df[c].nunique())} for c in df.columns]}


def demo_data() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    n = 90
    group = np.tile(["对照组", "处理A", "处理B"], 30)
    batch = np.repeat(["批次1", "批次2", "批次3"], 30)
    age = rng.normal(45, 10, n).round(1)
    effect = pd.Series(group).map({"对照组": 0, "处理A": 4, "处理B": 8}).to_numpy()
    biomarker = (20 + effect + .18 * age + np.repeat([0, 2, -1], 30) + rng.normal(0, 4, n)).round(3)
    response = (3 + .7 * biomarker + rng.normal(0, 4, n)).round(3)
    df = pd.DataFrame({"样本ID": [f"S{i+1:03}" for i in range(n)], "实验组": group,
                       "批次": batch, "年龄": age, "指标": biomarker, "响应值": response})
    df.loc[[7, 28, 63], "指标"] = np.nan
    return df


def fingerprint(content):
    return hashlib.sha256(content).hexdigest()
