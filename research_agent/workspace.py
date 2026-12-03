"""Persistent desktop document: page navigation never owns the uploaded file."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import os
import sys
from uuid import uuid4

import pandas as pd

from .export import dump_json, frame_from_snapshot, snapshot_payload


def user_data_dir():
    if os.getenv("RESEARCH_AGENT_HOME"):
        return Path(os.environ["RESEARCH_AGENT_HOME"])
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    path = base/"工作数据"
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path/f".write_test-{uuid4().hex}"
        probe.write_text("ok")
        probe.unlink()
        return path
    except OSError:
        return Path(os.getenv("LOCALAPPDATA", str(Path.home())))/"ResearchAgent"


@dataclass
class Workspace:
    raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    source: str = ""
    codebook: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    confirmed: bool = False
    revision: int = 0
    recycled: pd.DataFrame = field(default_factory=pd.DataFrame)
    recycled_codebook: dict = field(default_factory=dict)
    column_order: list = field(default_factory=list)

    def load(self, data, source, *, codebook=None):
        from .variable_info import infer_dictionary
        self.raw, self.data = data.copy(deep=True), data.copy(deep=True)
        self.source, self.codebook, self.log = source, infer_dictionary(data,codebook), []
        self.recycled,self.recycled_codebook,self.column_order=pd.DataFrame(),{},[]
        self.confirmed = False
        self.revision += 1

    def apply(self, actions):
        from .preprocessing import apply_actions
        self.data, self.codebook, log = apply_actions(self.data, actions, self.codebook)
        self.log.extend(log)
        self.confirmed = False
        self.revision += 1

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # One atomic document prevents mismatched raw/cleaned data after interruption.
        temp = directory/f"document.{uuid4().hex}.tmp"
        document={"data":snapshot_payload(self.data),"raw":snapshot_payload(self.raw),
                  "source":self.source,"codebook":self.codebook,"log":self.log,
                  "confirmed":self.confirmed,"revision":self.revision}
        if len(self.recycled.columns):
            document["recycle"]={"columns":snapshot_payload(self.recycled),"codebook":self.recycled_codebook,
                                 "order":self.column_order}
        try:
            dump_json(temp, document)
            os.replace(temp, directory/"document.json")
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def restore(cls, directory):
        directory = Path(directory)
        obj = json.loads((directory/"document.json").read_text(encoding="utf-8"))
        recycle=obj.get("recycle",{})
        return cls(frame_from_snapshot(obj["raw"]),frame_from_snapshot(obj["data"]),obj["source"],obj["codebook"],
                   obj["log"],obj["confirmed"],obj["revision"],
                   frame_from_snapshot(recycle["columns"]) if recycle else pd.DataFrame(),
                   recycle.get("codebook",{}),recycle.get("order",[]))

    def editor_source(self):
        if not len(self.recycled.columns):
            return self.data,self.codebook
        if len(self.data)!=len(self.recycled) or set(self.data)&set(self.recycled):
            raise ValueError("变量回收站与数据集内容不匹配。")
        frame=pd.concat([self.data.reset_index(drop=True),self.recycled.reset_index(drop=True)],axis=1)
        return frame.loc[:,self.column_order],{**self.codebook,**self.recycled_codebook}
