import json
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from research_agent.preprocessing import CleaningAction,apply_actions,suggest_cleaning,short_name
from research_agent.variable_info import infer_dictionary,dictionary_frame,multiselect_summary,validate_answer_usage
from research_agent.models import AnalysisPlan
from research_agent.workspace import Workspace
from research_agent.discovery import CleaningSuggestion,CleaningSuggestions,model_cleaning,CleaningFieldBindingError
from research_agent.providers import ProviderConfig

@pytest.mark.parametrize("question,expected",[
    ("1、您最常使用哪种设备玩游戏？","游戏设备"),
    ("3、最近半年内，您平均每周花在游戏上的总时间大约是？","周游戏时长"),
    ("1、您获取游戏相关信息的主要渠道是？","游戏信息渠道"),
    ("2、您偏爱以下哪种游玩模式？","游玩模式偏好"),
    ("3、您会在以下哪种场景玩游戏？","游戏场景"),
    ("4、在以下游戏类型中，您最常玩的游戏是哪几种？","游戏类型偏好"),
    ("5、您选择一款游戏并持续游玩，最重要的原因是？","持续游玩动机"),
    ("6、您放弃一款曾经喜欢的游戏的主要原因是？","弃游原因"),
    ("1、在过去一年中，您在游戏内的花费大约是？","年度游戏支出"),
    ("3、您在游戏消费时，主要考虑哪些因素？","消费决策因素"),
    ("我享受游戏中探索宏大或细腻的故事与世界观","叙事探索偏好"),
])
def test_concise_survey_names(question,expected):assert short_name(question)==expected

def test_answer_structure_uses_within_cell_not_unique_combinations():
    df=pd.DataFrame({"来源":["朋友;短视频"]+["朋友"]*8+["短视频"],"游玩模式":["均可，看游戏类型而定"]*10,
                     "收入":["1001-3000元"]*10,"编号":[f"00{i}" for i in range(10)]})
    book=infer_dictionary(df)
    assert book["来源"]["answer_kind"]=="多选" and book["来源"]["multiple_rows"]==1
    assert book["来源"]["max_answers"]==2
    assert book["游玩模式"]["answer_kind"]=="单选"
    assert book["收入"]["level"]=="定序" and book["编号"]["level"]=="标识"
    counts=multiselect_summary(df,book).set_index("选项")
    assert counts.loc["朋友","受访者数"]==9 and counts.loc["短视频","受访者数"]==2
    assert counts.loc["朋友","个案百分比"]==90

def test_explicit_multi_with_single_answers_and_ambiguous_freetext():
    df=pd.DataFrame({"设备（可多选）":["手机","电脑","手机"],"备注":["先尝试;再决定","其他","暂时无"]})
    book=infer_dictionary(df)
    assert book["设备（可多选）"]["answer_kind"]=="多选"
    assert book["设备（可多选）"]["max_answers"]==1
    assert book["备注"]["answer_kind"]!="多选"
    cleaned,book,_=apply_actions(df,[CleaningAction("multiselect","设备（可多选）",r"[;；|]")])
    assert book["设备（可多选）__手机"]["answer_kind"]=="单选"
    assert infer_dictionary(cleaned)["设备（可多选）__手机"]["answer_kind"]=="单选"
    cleaned,book,_=apply_actions(df,[CleaningAction("multiselect","设备（可多选）",r"[;；|]"),CleaningAction("rename","设备（可多选）","设备")])
    assert "设备__手机" in cleaned and book["设备__手机"]["value_labels"]["1"]=="手机"
    remarks=pd.DataFrame({"您最喜欢的一款游戏是什么？请简要说明原因。":["游戏A;因为故事好","游戏B;因为故事好","游戏A"]})
    comment_info=infer_dictionary(remarks)[remarks.columns[0]]
    assert comment_info["answer_kind"]!="多选" and comment_info["max_answers"]==1

def test_multiselect_missing_dedup_tokens_and_downstream_guard():
    df=pd.DataFrame({"渠道":["A;A;B","A",None," ","B"]})
    clean,book,_=apply_actions(df,[CleaningAction("multiselect","渠道",r"[;；|]")])
    assert clean["渠道__A"].iloc[0]==1 and clean["渠道__B"].iloc[0]==1
    assert clean["渠道__A"].iloc[2:4].isna().all()
    assert book["渠道"]["answer_kind"]=="多选" and book["渠道__A"]["answer_kind"]=="单选"
    with pytest.raises(ValueError,match="多选"):validate_answer_usage(AnalysisPlan(kind="frequency",outcome="渠道"),book)
    validate_answer_usage(AnalysisPlan(kind="multiple_response",outcome="渠道__A",variables=["渠道__A","渠道__B"]),book)
    with pytest.raises(ValueError,match="多选"):apply_actions(df,[CleaningAction("category_encode","渠道")])

def test_type_dictionary_and_retention_persist_with_raw_snapshot(tmp_path):
    w=Workspace();w.load(pd.DataFrame({"所用时间":["2秒","3秒","4秒"],"性别":["男","女","男"]}),"test.csv")
    w.apply([CleaningAction("duration","所用时间"),CleaningAction("retain","",'["所用时间"]')]);w.save(tmp_path)
    again=Workspace.restore(tmp_path)
    assert list(again.data)==["所用时间"] and list(again.raw)==["所用时间","性别"]
    info=dictionary_frame(again.data,again.codebook)
    assert info.loc[0,"变量类型"]=="时长（秒）" and info.loc[0,"单位"]=="秒"
    assert again.log[-1]["action"]=="retain"

@pytest.mark.parametrize("kind,value,expected",[
    ("minmax","",[0.,.5,1.]),("log","",list(np.log([1.,2.,3.]))),("sqrt","",list(np.sqrt([1.,2.,3.]))),
    ("lower","",["ab","ab","cd"]),("text","",["1.0","2.0","3.0"]),
])
def test_reversible_scalar_transforms(kind,value,expected):
    df=pd.DataFrame({"x":["AB","Ab","Cd"] if kind=="lower" else [1.,2.,3.]})
    result,_,_=apply_actions(df,[CleaningAction(kind,"x",value)])
    if kind in {"text","lower"}:assert result.x.tolist()==expected
    else:np.testing.assert_allclose(result.x,expected)
    assert df.x.iloc[0] in (1.,"AB")

def test_labels_and_encoding_preserve_meanings():
    df=pd.DataFrame({"性别":["男","女",None]})
    labeled,book,_=apply_actions(df,[CleaningAction("label","性别","受访者性别"),CleaningAction("value_labels","性别",'{"男":"男性"}')])
    pd.testing.assert_frame_equal(labeled,df);assert book["性别"]["value_labels"]["男"]=="男性"
    encoded,book,_=apply_actions(df,[CleaningAction("category_encode","性别")])
    assert set(encoded["性别"].dropna())=={1.,2.} and len(book["性别"]["value_labels"])==2
    onehot,_,_=apply_actions(df,[CleaningAction("onehot","性别")]);assert onehot["性别__男"].isna().iloc[2]

@pytest.mark.parametrize("kind,expected",[("fill_mean",3.),("fill_median",3.),("fill_mode",1.),("fill_value",9.)])
def test_imputation_is_explicit_and_logged(kind,expected):
    values=[1.,1.,7.,np.nan] if kind=="fill_mode" else [1.,5.,np.nan]
    frame=pd.DataFrame({"x":values});r,_,log=apply_actions(frame,[CleaningAction(kind,"x","9")])
    assert r.x.iloc[-1]==expected and log[0]["action"]==kind and pd.isna(frame.x.iloc[-1])

def test_generate_multiple_columns_missing_and_division_guard():
    frame=pd.DataFrame({"a":[1.,2.,np.nan],"b":[3.,4.,5.]})
    config=json.dumps({"columns":["a","b"],"name":"合计"},ensure_ascii=False)
    r,_,_=apply_actions(frame,[CleaningAction("derive_sum","",config)])
    assert r["合计"].iloc[:2].tolist()==[4.,6.] and pd.isna(r["合计"].iloc[2])
    for kind in ("derive_mean","derive_difference","derive_ratio","derive_count"):
        r,_,_=apply_actions(frame,[CleaningAction(kind,"",config)]);assert "合计" in r
    frame.loc[0,"b"]=0
    with pytest.raises(ValueError,match="分母"):apply_actions(frame,[CleaningAction("derive_ratio","",config)])

def test_invalid_sample_and_outlier_flags_do_not_remove_rows():
    frame=pd.DataFrame({"用时":["2秒","50秒","3秒"],"a":[1.,2.,3.],"b":[1.,3.,3.],"c":[1.,np.nan,3.]})
    actions=[CleaningAction("flag_duration","用时","10"),CleaningAction("flag_straight","",json.dumps({"columns":["a","b","c"],"name":"直线"})),CleaningAction("flag_row_missing","",json.dumps({"columns":["a","b","c"],"name":"缺失过多","threshold":.3})),CleaningAction("flag_iqr","a")]
    r,book,_=apply_actions(frame,actions)
    assert len(r)==3 and r["用时_低用时"].tolist()==[1.,0.,1.]
    assert r["缺失过多"].tolist()==[0,1,0] and pd.isna(r["直线"].iloc[1])
    assert book["用时_低用时"]["unit"]=="0/1"

def test_winsor_filter_datetime_and_atomic_error():
    df=pd.DataFrame({"x":[1.,2.,3.,100.],"date":["2020-01-01","2020-01-02","2020-01-03","2020-01-04"]})
    r,_,_=apply_actions(df,[CleaningAction("winsorize","x","0.25,0.75")]);assert len(r)==4 and r.x.max()<100
    r,_,_=apply_actions(df,[CleaningAction("filter_range","x","1,3"),CleaningAction("datetime","date")]);assert len(r)==3 and pd.api.types.is_datetime64_any_dtype(r.date)
    with pytest.raises(ValueError):apply_actions(df,[CleaningAction("text","x"),CleaningAction("numeric","date")])
    assert df.x.dtype==np.dtype('float64')

def test_converted_storage_types_update_measurement_metadata():
    frame=pd.DataFrame({"测量值":["1.5","2.5","3.5"],"日期":["2020-01-01","2020-01-02","2020-01-03"]})
    clean,book,_=apply_actions(frame,[CleaningAction("numeric","测量值"),CleaningAction("datetime","日期")])
    assert book["测量值"]["level"]=="连续" and book["日期"]["level"]=="日期时间"
    clean,book,_=apply_actions(clean,[CleaningAction("minmax","测量值")],book)
    assert book["测量值"]["unit"]=="0–1"
    raw_info=infer_dictionary(frame)
    assert raw_info["日期"]["level"]=="日期时间"
    assert any(a.action=="datetime" for a in suggest_cleaning(frame))

def test_binary_missing_values_are_not_filled_with_fractional_categories():
    frame=pd.DataFrame({"二分类":[0.,1.,0.,1.,0.,1.,np.nan]})
    with pytest.raises(ValueError,match="二分类"):apply_actions(frame,[CleaningAction("fill_mean","二分类")])

def test_model_receives_metadata_not_values_and_rejects_verbose_names():
    df=pd.DataFrame({"信息渠道":["private-A;private-B","private-A","private-B"]})
    bad=CleaningSuggestions(actions=[CleaningSuggestion(action="rename",column="信息渠道",value="x"*21,reason="test")])
    good=CleaningSuggestions(actions=[CleaningSuggestion(action="answer_kind",column="信息渠道",value="多选",reason="test")])
    with patch("research_agent.discovery.structured_call",side_effect=[bad,good]) as call:
        result=model_cleaning(df,ProviderConfig())
    field=call.call_args.args[2]["schema"]["fields"][0]
    assert field["variable_type"]=="多选" and field["max_answers"]==2
    assert "private-A" not in str(call.call_args_list) and len(result)==1
