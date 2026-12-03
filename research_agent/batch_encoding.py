"""Review choices with the model selected for the current preprocessing plan."""
from pydantic import BaseModel, ConfigDict, Field

from .providers import structured_call
from .survey import batch_actions
from .variable_info import TYPE_LABELS


class EncodingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    order: list[int]
    reason: str = Field(min_length=2,max_length=160)


class EncodingAdvice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[EncodingDecision]


def model_batch_actions(config, fields):
    system=("你是问卷编码助手。逐项解释建议编码方法和依据，每个字段各返回一个 items 项。"
            "field 使用给定 ID。order 留空采用给定顺序；只可为可调整编码顺序的字段提供包含全部选项序号且无重复的排列。"
            "定序沿用核实过的本机顺序，多选每项使用 0/1 指示，各题跳题保留缺失。"
            "不要改变字段类型、合并选项、推断或删除缺失。reason 用简短中文。")
    advice={}
    for offset in range(0,len(fields),18):
        batch={f"F{i+1:03d}":field for i,field in enumerate(fields[offset:offset+18],offset)}
        payload={"fields":[{"id":ident,"name":field["column"],"type":TYPE_LABELS[field["type"]],
                            "adjustable_order":field["type"] in {"nominal","binary"},
                            "options":[{"id":i,"label":label} for i,label in enumerate(field["labels"],1)]}
                           for ident,field in batch.items()]}
        for attempt in range(2):
            try:
                answer=structured_call(config,system,payload,EncodingAdvice)
                decoded={}
                for item in answer.items:
                    field=batch.get(item.field)
                    if field is None or item.field in decoded:
                        raise ValueError("模型引用了未知或重复的变量。")
                    labels=field["labels"]
                    if item.order and (field["type"] not in {"nominal","binary"} or
                                       sorted(item.order)!=list(range(1,len(labels)+1))):
                        raise ValueError("模型返回的编码顺序与原选项不匹配。")
                    decoded[item.field]={"order":[labels[i-1] for i in item.order],"reason":item.reason.strip()}
                if decoded.keys()!=batch.keys() or any(not item["reason"] for item in decoded.values()):
                    raise ValueError("模型需要为每个字段提供编码依据。")
            except ValueError as exc:
                if attempt:
                    raise ValueError(f"编码建议未能通过核对。{exc}") from exc
                payload={**payload,"correction":str(exc)}
            else:
                advice.update({batch[ident]["ref"]:decision for ident,decision in decoded.items()})
                break
    return batch_actions(fields,advice,f"{config.provider} · {config.model}")
