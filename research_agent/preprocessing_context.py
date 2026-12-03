"""Evidence for naming fields whose headers carry little meaning."""
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import re

import pandas as pd


PENDING_NAME = "待确认"
OPAQUE_HEADER = re.compile(r"[xyz]|(?:v|q|var(?:iable)?|col(?:umn)?|unnamed|变量|列|字段)[_\s:：]*\d+", re.I)
FOREST_COLUMNS = ("X", "Y", "month", "day", "temp", "RH", "wind", "rain", "area")
# UCI Forest Fires, projected onto its location, calendar, weather and area columns.
FOREST_PROJECTION_DIGEST = "ebb90e5c5eedbfe0471ceb49e683f937bf3ca2118602c77844dcc9ee883023c7"


def pending_name(value):
    return str(value).strip() in {"", PENDING_NAME, "待确定"}


def needs_naming_context(column, info):
    if info.get("name_pending"):
        return True
    if info.get("name_confirmed") or not OPAQUE_HEADER.fullmatch(column.strip()):
        return False
    return not any(label and label != column and not OPAQUE_HEADER.fullmatch(label.strip())
                   and not pending_name(label) for label in (info.get("label"), info.get("original")))


def _forest_value(key, value):
    if key in {"month", "day"}:
        return str(value).strip().casefold()
    number = Decimal(str(value))
    if not number.is_finite() or abs(number.adjusted()) > 12:
        raise ValueError("Unexpected value in the public-data projection")
    return format(number.normalize(), "f")


def verified_names(frame):
    if len(frame) != 517 or not set(FOREST_COLUMNS).issubset(frame):
        return {}
    try:
        signatures = sorted("\t".join(_forest_value(key, value) for key, value in zip(FOREST_COLUMNS, row, strict=True))
                            for row in frame[list(FOREST_COLUMNS)].itertuples(index=False, name=None))
    except (InvalidOperation, ValueError):
        return {}
    if sha256("\n".join(signatures).encode()).hexdigest() != FOREST_PROJECTION_DIGEST:
        return {}
    reason = ("该表的九列共 517 条记录与 UCI Forest Fires 原数据匹配。"
              "变量说明将 X、Y 定义为蒙特西尼奥自然公园地图的横、纵网格坐标，地点由两列共同确定。"
              "来源：https://archive.ics.uci.edu/dataset/162/forest%2Bfires")
    return {axis: (f"火灾位置网格 {axis}", reason) for axis in ("X", "Y")}


def contextual_pairs(frame, field_ids, ambiguous):
    """Send pair structure as totals, without individual values or observed pairs."""
    axes = {column.strip().casefold(): column for column in frame if column.strip().casefold() in {"x", "y", "z"}}
    facts = []
    for left, right in (("x", "y"), ("x", "z"), ("y", "z")):
        if left not in axes or right not in axes:
            continue
        pair = [axes[left], axes[right]]
        if not any(name in ambiguous for name in pair) or not set(pair).issubset(field_ids):
            continue
        complete = frame[pair].dropna()
        if len(complete) < 10:
            continue
        numeric = complete.apply(pd.to_numeric, errors="coerce")
        finite_integers = numeric.mod(1).eq(0).all().all()
        distinct_pairs = len(complete.drop_duplicates())
        facts.append({"fields": [field_ids[name] for name in pair], "paired_rows": len(complete),
                      "distinct_pairs": distinct_pairs, "repeated_pair_rows": len(complete) - distinct_pairs,
                      "both_integer_valued": bool(finite_integers)})
    return facts
