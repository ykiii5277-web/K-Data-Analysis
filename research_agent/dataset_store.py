"""Persistent local dataset warehouse. Published snapshots are never overwritten."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import re
import shutil
import uuid
from .workspace import Workspace
from .data import IMPORT_SUFFIXES
from .export import dump_json
from .variable_info import infer_dictionary


def metadata_valid(entry, identifier):
    required = {"id", "name", "kind", "source_id", "source", "rows", "columns", "created_utc", "sha256"}
    if not isinstance(entry, dict) or not required.issubset(entry) or entry["id"] != identifier:
        return False
    if entry["kind"] not in ("original", "derived"):
        return False
    if not all(isinstance(entry[key], str) for key in ("name", "source", "created_utc", "sha256")):
        return False
    if not all(type(entry[key]) is int and entry[key] >= 0 for key in ("rows", "columns")):
        return False
    identifiers = (entry["source_id"], entry.get("dataset_id", identifier))
    if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) for value in identifiers):
        return False
    revision = entry.get("revision_number", 1)
    if type(revision) is not int or revision < 1 or not isinstance(entry.get("provenance", {}), dict):
        return False
    try:
        datetime.fromisoformat(entry["created_utc"])
    except ValueError:
        return False
    return True


class DatasetStore:
    def __init__(self,root):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)

    def path(self,identifier):
        if not re.fullmatch(r"[0-9a-f]{32}",identifier or ""):raise ValueError("数据集编号无效。")
        path=(self.root/identifier).resolve()
        if path.parent!=self.root:raise ValueError("数据集路径无效。")
        return path

    def list(self):
        entries=[]
        for child in self.root.iterdir():
            if not child.is_dir() or not re.fullmatch(r"[0-9a-f]{32}",child.name):continue
            try:
                value=json.loads((self.path(child.name)/"dataset.json").read_text(encoding="utf-8"))
                if metadata_valid(value, child.name):
                    entries.append(value)
            except (OSError,ValueError,KeyError):continue
        return sorted(entries,key=lambda item:(item["created_utc"],item["id"]),reverse=True)

    @staticmethod
    def key(entry):
        return entry.get("dataset_id",entry["id"])

    def datasets(self):
        """One current snapshot per dataset. Imported sources stay attached to its lineage."""
        current={}
        for entry in self.list():
            if not entry.get("provenance",{}).get("input_only"):
                key=self.key(entry)
                if self.trash_marker(key).is_file():continue
                if key not in current or entry.get("revision_number",1)>current[key].get("revision_number",1):
                    current[key]=entry
        return list(current.values())

    def current(self,dataset_id):
        for entry in self.datasets():
            if self.key(entry)==dataset_id:return entry
        raise ValueError("仓库中找不到该数据集。")

    def revisions(self,dataset_id):
        entries=[entry for entry in self.list() if self.key(entry)==dataset_id]
        return sorted(entries,key=lambda entry:entry.get("revision_number",1),reverse=True)

    def trash_marker(self,dataset_id):
        if not re.fullmatch(r"[0-9a-f]{32}",dataset_id or ""):
            raise ValueError("数据集编号无效。")
        folder=self.root/".trash"
        if folder.resolve()!=folder:raise ValueError("回收站目录无效。")
        return folder/(dataset_id+".json")

    def trash(self,dataset_id):
        entry=self.current(dataset_id)
        marker=self.trash_marker(dataset_id)
        marker.parent.mkdir(exist_ok=True)
        staging=marker.with_name(f"{dataset_id}.{uuid.uuid4().hex}.tmp")
        dump_json(staging,{"name":entry["name"],"deleted_utc":datetime.now(timezone.utc).isoformat()})
        staging.replace(marker)

    def trashed(self):
        entries=[]
        for marker in (self.root/".trash").glob("*.json"):
            try:
                if self.trash_marker(marker.stem)==marker:
                    data=json.loads(marker.read_text(encoding="utf-8"))
                    if not data.get("purged"):
                        entries.append({"id":marker.stem,"name":data["name"],"deleted_utc":data["deleted_utc"]})
            except (OSError,ValueError,KeyError):
                continue
        return sorted(entries,key=lambda row:row["deleted_utc"],reverse=True)

    def restore_trashed(self,dataset_id):
        marker=self.trash_marker(dataset_id)
        revisions=self.revisions(dataset_id)
        if not marker.is_file() or not revisions or json.loads(marker.read_text(encoding="utf-8")).get("purged"):
            raise ValueError("回收站中找不到可恢复的此数据集。")
        entry=self.get(revisions[0]["id"])
        self.validate_name(entry["name"],entries=self.datasets())
        marker.unlink()
        return entry

    def purge_trashed(self, dataset_id):
        marker = self.trash_marker(dataset_id)
        if not marker.is_file():
            raise ValueError("请先将数据集移入回收站。")
        records = {entry["id"]: entry for entry in self.list()}

        def ancestry(ids):
            tree = set()
            pending = list(ids)
            while pending:
                identifier = pending.pop()
                if identifier in tree or identifier not in records:
                    continue
                tree.add(identifier)
                entry = records[identifier]
                pending.extend((entry["source_id"], entry.get("parent_id")))
            return tree

        deleted = {dataset_id}
        for file in marker.parent.glob("*.json"):
            try:
                if file != marker and self.trash_marker(file.stem) == file and json.loads(file.read_text(encoding="utf-8")).get("purged"):
                    deleted.add(file.stem)
            except (OSError, ValueError):
                continue
        removable = ancestry(entry["id"] for entry in records.values() if self.key(entry) in deleted)
        protected = ancestry(entry["id"] for entry in records.values()
                             if self.key(entry) not in deleted and not entry.get("provenance", {}).get("input_only"))
        targets = []
        for identifier in removable - protected:
            path = self.path(identifier)
            if path != self.root / identifier:
                raise ValueError("回收文件的目录无效。")
            targets.append(path)

        value = json.loads(marker.read_text(encoding="utf-8"))
        value["purged"] = True
        staging = marker.with_suffix(".tmp")
        dump_json(staging, value)
        staging.replace(marker)
        for path in targets:
            shutil.rmtree(path)

    def unique_name(self,name):
        base=name.strip()[:75] or "数据集";names={e["name"].casefold() for e in self.list()};candidate=base;i=2
        while candidate.casefold() in names:candidate=f"{base} ({i})";i+=1
        return candidate

    def validate_name(self,name,exclude=None,entries=None):
        name=name.strip()
        if not name or len(name)>100 or any(ord(c)<32 for c in name):raise ValueError("数据集名称需为 1–100 个可见字符。")
        if any(e["id"]!=exclude and e["name"].casefold()==name.casefold() for e in (self.list() if entries is None else entries)):
            raise ValueError("仓库中已有同名数据集，请换一个名称。")
        return name

    def save(self,workspace,name,kind,source_id=None,parent_id=None,provenance=None,original_bytes=None,dataset_id=None,sample_type=None):
        identifier=uuid.uuid4().hex
        if kind not in {"original","derived"}:raise ValueError("数据集种类无效。")
        if sample_type not in (None,"unknown","paired","independent"):
            raise ValueError("无效的样本类型。")
        revision_number=1
        if dataset_id is not None:
            current=self.current(dataset_id)
            if kind!="derived" or current["id"]!=parent_id:
                raise ValueError("数据集已有更新，请重新打开当前版本再编辑。")
            name=self.validate_name(name,exclude=current["id"],entries=self.datasets())
            revision_number=current.get("revision_number",1)+1
        else:
            name=self.validate_name(name,entries=self.datasets() if kind=="derived" else None)
        if kind=="derived":
            if not source_id:raise ValueError("整理版本需关联原始数据集。")
            original=self.get(source_id)
            if original["kind"]!="original":raise ValueError("原始数据关联无效。")
            if parent_id:
                parent = self.get(parent_id)
                if parent["source_id"] != source_id:
                    raise ValueError("父数据集不属于同一份原始数据。")
            raw,_=self.load(source_id)
            if not workspace.raw.equals(raw.raw):raise ValueError("整理版本的原始数据与仓库源不一致。")
        else:source_id=identifier;parent_id=None
        if sample_type is None and parent_id:
            sample_type=parent.get("sample_type","unknown")
        staging=(self.root/(".pending_"+identifier)).resolve();target=self.path(identifier)
        if staging.parent!=self.root:raise ValueError("临时路径无效。")
        staging.mkdir()
        # Workspace.save commits a single document containing raw/data/codebook/log.
        workspace.save(staging)
        document=staging/"document.json"
        info={"id":identifier,"name":name,"kind":kind,"source_id":source_id,"parent_id":parent_id,
              "sample_type":sample_type or "unknown","dataset_id":dataset_id or identifier,"revision_number":revision_number,
              "source":workspace.source,"rows":len(workspace.data),"columns":len(workspace.data.columns),
              "created_utc":datetime.now(timezone.utc).isoformat(),"sha256":hashlib.sha256(document.read_bytes()).hexdigest(),
              "provenance":provenance or {}}
        sheet = original.get("sheet") if kind == "derived" else (provenance or {}).get("import_sheet")
        if sheet:
            info["sheet"] = sheet
        if original_bytes is not None:
            suffix=Path(workspace.source).suffix.lower()
            if suffix not in IMPORT_SUFFIXES:suffix=".bin"
            file=staging/("uploaded"+suffix);file.write_bytes(original_bytes)
            info["uploaded_file"]=file.name;info["uploaded_sha256"]=hashlib.sha256(original_bytes).hexdigest()
        dump_json(staging/"dataset.json",info)
        staging.replace(target)
        return info

    def save_original(self,frame,source,original_bytes=None,*,input_only=False,codebook=None,sheet=None,sample_type=None):
        w=Workspace();w.load(frame,source,codebook=codebook)
        name=self.unique_name("原始 · "+Path(source).stem)
        provenance = {"input_only": True} if input_only else {}
        if sheet:
            provenance["import_sheet"] = sheet
        return self.save(w,name,"original",original_bytes=original_bytes,provenance=provenance,sample_type=sample_type)

    def get(self,identifier):
        folder=self.path(identifier)
        try:info=json.loads((folder/"dataset.json").read_text(encoding="utf-8"))
        except (OSError,ValueError) as exc:raise ValueError("仓库数据集不存在或元信息损坏。") from exc
        if not metadata_valid(info, identifier):
            raise ValueError("仓库数据集元信息损坏。")
        try:digest=hashlib.sha256((folder/"document.json").read_bytes()).hexdigest()
        except OSError as exc:raise ValueError("数据集内容文件缺失或无法读取，请重新导入原始数据。") from exc
        if digest!=info.get("sha256"):raise ValueError("数据集内容已在程序外改变，校验未通过。请重新导入，不覆盖已有版本。")
        return info

    def load(self,identifier):
        info=self.get(identifier)
        w=Workspace.restore(self.path(identifier))
        return w,info

    def record_activity(self, revision, kind, action, detail):
        folder=self.path(revision)/"activity"
        if not folder.parent.is_dir():
            return
        folder.mkdir(exist_ok=True)
        identifier=uuid.uuid4().hex
        temp=folder/(identifier+".tmp")
        dump_json(temp,{"created":datetime.now(timezone.utc).isoformat(),"category":kind,"action":action,"detail":detail})
        temp.replace(folder/(identifier+".json"))

    def activities(self, revision):
        for file in (self.path(revision)/"activity").glob("*.json"):
            try:
                item=json.loads(file.read_text(encoding="utf8"))
                if not isinstance(item, dict) or not isinstance(item.get("created"), str):
                    continue
                datetime.fromisoformat(item["created"])
                yield item["created"],item["category"],item["action"],item["detail"]
            except (KeyError,OSError,ValueError):
                continue

    def rename(self,identifier,name):
        info=self.get(identifier);info["name"]=self.validate_name(name,exclude=identifier,entries=self.datasets())
        self.update_entry(info)
        return info

    def update_entry(self, info):
        folder = self.path(info["id"])
        temp = folder / f"dataset.{uuid.uuid4().hex}.tmp"
        dump_json(temp, info)
        temp.replace(folder / "dataset.json")

    def migrate_legacy(self,session):
        marker=self.root/"legacy_import.json"
        if marker.exists() or not (Path(session)/"document.json").exists():return
        w=Workspace.restore(session)
        if w.raw.empty:return
        raw=self.save_original(w.raw,w.source or "历史项目")
        ids=[raw["id"]]
        if not w.data.equals(w.raw) or w.log:
            w.codebook=infer_dictionary(w.data,w.codebook);w.confirmed=True
            derived=self.save(w,self.unique_name("历史整理 · "+Path(w.source or "项目").stem),"derived",raw["id"],raw["id"],{"migration":"previous_session"})
            ids.append(derived["id"])
        dump_json(marker,{"datasets":ids,"note":"历史数据仅存入仓库，不自动载入首页。"})
