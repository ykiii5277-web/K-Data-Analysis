"""Proposal editing state. Generating a plan cannot change its input dataset."""
from dataclasses import dataclass,field
import json
from .preprocessing import CleaningAction,apply_actions
from .preprocessing_context import PENDING_NAME, pending_name
from .variable_info import VARIABLE_TYPES, infer_dictionary, storage_type, variable_type

COLUMN_ACTIONS={"copy","multiselect","onehot","flag_missing","flag_iqr","flag_duration","flag_straight","flag_row_missing","derive_sum","derive_mean","derive_difference","derive_ratio","derive_count","retain"}
STRUCTURAL_ACTIONS=COLUMN_ACTIONS|{"deduplicate","filter_range"}

@dataclass
class PlanDraft:
    source:str
    label:str
    rows:dict
    optional:list=field(default_factory=list)
    user_actions:list=field(default_factory=list)
    approved:set=field(default_factory=set)
    recycled:set=field(default_factory=set)
    purged:set=field(default_factory=set)
    checked:set=field(default_factory=set)
    column_order:list=field(default_factory=list)

    @classmethod
    def from_suggestions(cls,frame,book,actions,source,label):
        dictionary=infer_dictionary(frame,book)
        rows={}
        for column, info in dictionary.items():
            storage=storage_type(frame[column],info.get("unit"))
            needs_name=bool(info.get("name_pending"))
            rows[column]={"name":"" if needs_name else column,"name_review":needs_name,
                          "storage":storage,"input_storage":storage,"storage_value":"",
                          "level":info["level"],"answer_kind":info["answer_kind"],
                          "unit":info.get("unit",""),"evidence":info["evidence"],"recommendations":[]}
            if info["variable_type"] in {"numeric","duration","datetime"}:
                rows[column]["storage"]=info["variable_type"]
        optional=[]
        reviews=set()
        for a in actions:
            if a.column not in rows and a.action not in STRUCTURAL_ACTIONS:continue
            if a.column in rows:rows[a.column]["recommendations"].append(a.to_dict())
            if a.action=="rename":rows[a.column]["name"]=a.value
            elif a.action=="review_name":reviews.add(a.column)
            elif a.action in {"numeric","duration","datetime","text","boolean"}:
                rows[a.column]["storage"]=a.action
                rows[a.column]["storage_value"]=a.value if a.action=="datetime" else ""
                if a.action in {"duration","datetime","boolean"}:
                    rows[a.column].update(level={"duration":"连续","datetime":"日期时间","boolean":"二分类"}[a.action],
                                          answer_kind="单选" if a.action=="boolean" else "单值")
            elif a.action in {"level","answer_kind"}:rows[a.column][a.action]=a.value
            elif a.action=="variable_type":cls._set_type(rows[a.column],a.value)
            else:optional.append(CleaningAction(a.action,a.column,a.value,a.reason,a.action not in STRUCTURAL_ACTIONS))
        for column in reviews:
            rows[column].update(name="",name_review=True)
            cls._set_type(rows[column],"review")
        return cls(source,label,rows,optional)

    @staticmethod
    def row_type(row):
        return variable_type({**row,"unit":"秒" if row["storage"]=="duration" else ""})

    @staticmethod
    def _set_type(row,key):
        _,level,kind,_=VARIABLE_TYPES[key]
        target={"numeric":"numeric","duration":"duration","datetime":"datetime","text":"text"}.get(key)
        if key=="numeric" and row["input_storage"]=="duration":
            target="duration"
        row.update(level=level,answer_kind=kind,storage=target or row["input_storage"],storage_value="")

    def set_variable_type(self,column,key):
        self._set_type(self.rows[column],key)

    def actions(self):
        extra=[a for index,a in enumerate(self.optional) if a.selected and (a.action not in STRUCTURAL_ACTIONS or index in self.approved)]
        # Initial cleanup of input fields may precede their proposed conversions.
        # Later custom operations stay in order, including cleanup of newly created fields.
        early={"trim","missing","recode","replace_text","lower"}
        actions=[a for a in extra if a.action in early]
        prefix=0
        for a in self.user_actions:
            if a.action not in early or a.column not in self.rows:break
            actions.append(a);prefix+=1
        for c,row in self.rows.items():
            name=row["name"].strip()
            if pending_name(name):
                actions.append(CleaningAction("review_name",c,"","待用户命名"))
            elif name!=c or row["name_review"]:
                basis=next((a["reason"] for a in row["recommendations"] if a["action"]=="rename" and a["value"]==name),
                           f"{self.label}，经用户预览后保存")
                actions.append(CleaningAction("rename",c,name,basis))
            key=self.row_type(row)
            target={"numeric":"numeric","duration":"duration","datetime":"datetime","text":"text"}.get(key)
            if key=="binary" and row["storage"]=="boolean":
                target="boolean"
            if target and (target!=row["input_storage"] or row["storage_value"]):
                actions.append(CleaningAction(target,c,row["storage_value"],"按变量类型转换"))
            actions.append(CleaningAction("variable_type",c,key,"用户审阅后的变量类型"))
        actions += [a for a in extra if a.action not in early]
        for action in self.user_actions[prefix:]:
            if action.action == "derive_transform":
                config=json.loads(action.value)
                actions.append(CleaningAction("copy",action.column,config["name"],action.reason))
                actions.append(CleaningAction(config["operation"],config["name"],config["parameter"],action.reason,
                                              trace={"source":action.column,"target":config["name"]}))
            else:
                actions.append(action)
        if self.column_order:
            actions.append(CleaningAction("order_columns", value=json.dumps(self.column_order, ensure_ascii=False),
                                          reason="按变量表的拖动顺序排列数据列"))
        return actions

    def signature(self):
        return json.dumps({"source":self.source,"rows":self.rows,"recycled":sorted(self.recycled),"purged":sorted(self.purged),
                           "actions":[a.to_dict() for a in self.actions()]},ensure_ascii=False,sort_keys=True)

    def preview(self,workspace,*,with_references=False):
        frame,book,log,refs=apply_actions(workspace.data,self.actions(),workspace.codebook,
                                        return_mapping=True,recycled=self.recycled | self.purged)
        for column,ref in refs.items():
            row=self.rows.get(ref)
            if row and row["name_review"] and not pending_name(row["name"]):
                book[column].pop("name_pending",None)
                book[column]["name_confirmed"]=True
        return (frame,book,log,refs) if with_references else (frame,book,log)

    def fields(self,workspace):
        """Projected data plus stable field references, before the final atomic renames."""
        frame,book,_,references=self.preview(workspace,with_references=True)
        return frame,book,references
