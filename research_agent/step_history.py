"""Store completed single-step previews by dataset without storing input snapshots."""
from base64 import b64decode, b64encode
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from uuid import uuid4

import pandas as pd

from .analysis import AnalysisResult
from .export import clean_json
from .models import AnalysisPlan


PREVIEW_HISTORIES = (
    ("manual_previews.sqlite3", "生成记录", "自主分析"),
    ("step_previews.sqlite3", "执行记录", "执行清单"),
)


def record_label(entry):
    stamp = datetime.fromisoformat(entry["created"]).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    step = f"第 {entry['step']} 步 · " if entry["step"] else ""
    return f"{stamp} · {step}{entry['method']} · {entry['processor']}"


class StepHistory:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("""CREATE TABLE IF NOT EXISTS previews (
                id TEXT PRIMARY KEY, dataset TEXT NOT NULL, created TEXT NOT NULL,
                step INTEGER NOT NULL, method TEXT NOT NULL, processor TEXT NOT NULL, payload TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS previews_dataset ON previews(dataset, created)")
            yield db

    def save(self, dataset, number, processor, plan, result, images, model_report):
        payload = {
            "plan": plan.model_dump(mode="json"),
            "result": {"method": result.method, "n_input": result.n_input, "n_used": result.n_used,
                       "n_dropped": result.n_dropped, "metrics": result.metrics, "diagnostics": result.diagnostics,
                       "warnings": result.warnings, "notes": result.notes,
                       "tables": {name: table.to_dict(orient="split") for name, table in result.tables.items()}},
            "charts": [b64encode(data).decode("ascii") for data in images], "model_report": model_report,
        }
        payload = json.dumps(clean_json(payload), ensure_ascii=False, allow_nan=False)
        with self.connection() as db:
            db.execute("INSERT INTO previews VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (uuid4().hex, dataset, datetime.now(timezone.utc).isoformat(), number,
                        result.method, processor, payload))

    def records(self, dataset):
        if not self.path.exists():
            return []
        with self.connection() as db:
            return db.execute("""SELECT id, created, step, method, processor FROM previews
                                 WHERE dataset=? ORDER BY created DESC""", (dataset,)).fetchall()

    def open(self, dataset, identifier):
        with self.connection() as db:
            row = db.execute("SELECT step, payload FROM previews WHERE dataset=? AND id=?",
                             (dataset, identifier)).fetchone()
        if row is None:
            raise ValueError("该临时结果已不存在。")
        payload = json.loads(row["payload"])
        result = payload["result"]
        result["tables"] = {name: pd.DataFrame(**table) for name, table in result["tables"].items()}
        return (row["step"], AnalysisPlan.model_validate(payload["plan"]), AnalysisResult(**result),
                [b64decode(data) for data in payload["charts"]], payload["model_report"])

    def delete(self, dataset, identifier):
        with self.connection() as db:
            db.execute("DELETE FROM previews WHERE dataset=? AND id=?", (dataset, identifier))
