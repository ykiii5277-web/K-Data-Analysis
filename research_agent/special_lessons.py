"""Reproducible, domain-named examples for the specialist methods."""
from itertools import product
from zlib import crc32

import numpy as np
import pandas as pd

from .method_lessons import Lesson
from .models import AnalysisPlan
from .special_catalog import SPECIAL
from .special_design import orthogonal_array, simplex_grid
from .variable_info import infer_dictionary


TITLES = {
    "meta_continuous":"八项教学干预试验", "meta_binary":"复诊提醒措施的多中心证据", "meta_proportion":"儿童活动参与率汇总",
    "meta_mean":"各地通勤时间调查", "meta_corr":"练习时长与分数的多研究相关", "meta_ratio":"培训完成优势比综述",
    "meta_p":"多地改版试验的证据汇合", "meta_iv":"各地补贴效应的联合估计",
    "power_principles":"两套课程的试验规模", "power_mean":"包装工时均值差的样本量", "power_anova":"三种排班的比较计划",
    "power_ratio":"班车提醒与准时率", "power_corr":"运动与心率的相关研究方案", "power_linear":"新增特征的解释力",
    "power_glm":"服务提醒的二项与计数设计",
    "fin_event":"模拟股票公告日", "fin_factor":"模拟基金风格暴露", "fin_performance":"模拟组合的历史绩效",
    "fin_portfolio":"三类资产的历史权重", "fin_returns":"复权价格转收益率", "fin_risk":"模拟日损失的尾部估计",
    "bayes_prop":"提醒后的到访比例", "bayes_mcnemar":"同一批听众的前后识别", "bayes_table":"年龄与器材偏好",
    "bayes_t":"同一批包裹的两道称重", "bayes_anova":"三种包装线速度", "bayes_corr":"运动记录与步频", "bayes_reg":"负载和设备温度",
    "latent_lpa":"学习时长、笔记量与复习频率", "latent_lca":"学生的三项学习习惯",
    "mixed_lmm":"班级内学习成绩", "mixed_glmm":"门店内重复订购行为",
    "qc_plot":"零件尺寸的分布", "qc_rsm":"温度与压力对产量的响应面", "qc_nonlinear":"保温状态下的指数冷却",
    "qc_tost":"卡尺与数显仪的直径等价性", "qc_doe":"表面加工的全因子排程", "qc_uniform":"配方与温度范围内的均匀安排",
    "qc_control":"灌装重量的按时监测", "qc_capability":"零件尺寸的过程能力", "qc_mood":"三工位的处理时间中位数",
    "qc_msa":"量具与评测员的交叉试验", "qc_dsd":"多项工艺因素的初筛", "qc_doehlert":"涂层配方的球壳设计",
    "qc_small_ccd":"烘焙工艺的精简二阶设计", "qc_mix_design":"三类颜料的配方设计",
    "qc_rcbd":"多个地块的肥料试验", "qc_latin":"产线与生产日的配平", "qc_bibd":"不完全评审场次",
    "qc_augment":"补充烘焙试验点", "qc_doe_anova":"涂装主效应与交互", "qc_screen":"筛选设备耗电的因素",
    "qc_multi":"同时优化产量和能耗", "qc_mix_fit":"颜料组合的抗褪色程度",
    "qc_block_anova":"控制地块差异后的施肥比较", "qc_taguchi_design":"生产线的田口正交计划",
    "qc_taguchi_fit":"异噪条件下的工艺组合", "qc_diagnose":"烘焙排程的可估计性",
}


def meta_case(kind,rng):
    n=8
    first=rng.integers(45,121,n)
    second=rng.integers(45,121,n)
    rate=rng.uniform(.25,.55,n)
    values={
        "meta_continuous":{"试验组人数":first,"试验组成绩均值":rng.normal(77,3,n),"试验组标准差":rng.uniform(6,10,n),
            "对照组人数":second,"对照组成绩均值":rng.normal(72,3,n),"对照组标准差":rng.uniform(6,10,n)},
        "meta_binary":{"提醒组复诊数":rng.binomial(first,rate+.17),"提醒组总数":first,
                       "常规组复诊数":rng.binomial(second,rate),"常规组总数":second},
        "meta_proportion":{"参加活动人数":rng.binomial(first,rate),"受访总数":first},
        "meta_mean":{"通勤调查人数":first,"单程通勤均值（分钟）":rng.normal(35,7,n),"通勤标准差":rng.uniform(6,12,n)},
        "meta_corr":{"练习成绩 Pearson r":rng.uniform(.18,.59,n),"样本量":first},
        "meta_ratio":{"培训完成 OR":rng.uniform(1.05,2.1,n),"log OR 标准误":rng.uniform(.09,.24,n)},
        "meta_p":{"独立试验 p 值":rng.uniform(.012,.52,n)},
        "meta_iv":{"补贴估计效应":rng.normal(.42,.1,n),"效应标准误":rng.uniform(.05,.20,n)},
    }[kind]
    study="研究中心"
    return pd.DataFrame({study:[f"中心{i+1:02d}" for i in range(n)],**values}),{"variables":list(values),"group":study}


def finance_case(kind,rng):
    n=125
    market=rng.normal(.0004,.012,n)
    m=market*.75+rng.normal(.0002,.008,n)
    value=rng.normal(.0002,.006,n)
    rates=rng.normal(.0002,.004,n)
    if kind=="fin_event":
        m[89:93]+=np.array([.008,.035,.018,.012])
    frame=pd.DataFrame({"交易日序":np.arange(1,n+1),"资产收益":m,"市场收益":market,"价值因子":value,"债券收益":rates})
    roles={
        "fin_event":{"variables":["资产收益","市场收益"],"time":"交易日序"},
        "fin_factor":{"outcome":"资产收益","predictors":["市场收益","价值因子"]},
        "fin_performance":{"outcome":"资产收益","predictors":["市场收益"],"time":"交易日序"},
        "fin_portfolio":{"variables":["资产收益","市场收益","债券收益"]},
        "fin_returns":{"variables":["基金复权价格","市场复权指数"],"time":"交易日序"},
        "fin_risk":{"outcome":"资产收益"},
    }[kind]
    if kind=="fin_returns":
        frame["基金复权价格"]=100*np.cumprod(1+m)
        frame["市场复权指数"]=100*np.cumprod(1+market)
    return frame,roles


def bayes_case(kind,rng):
    n=120
    x=rng.normal(0,1,n)
    z=rng.normal(0,1,n)
    age=rng.choice(["少年","成年","老年"],n)
    trend=rng.choice(["基础","加强","加速"],n)
    outcome=21+2*x+1.1*z+rng.normal(0,1,n)
    first=rng.binomial(1,.48,n)
    second=np.where(first==1,rng.binomial(1,.84,n),rng.binomial(1,.37,n))
    if kind in {"bayes_prop","bayes_mcnemar"}:
        return pd.DataFrame({"前测识别":first,"后测识别":second,"已到访":rng.binomial(1,.41,n)}), {
            "outcome":"已到访"} if kind=="bayes_prop" else {"variables":["前测识别","后测识别"]}
    if kind=="bayes_table":
        probability=np.where(age=="少年",.73,np.where(age=="成年",.45,.2))
        return pd.DataFrame({"年龄层":age,"器材偏好":np.where(rng.random(n)<probability,"器材甲","器材乙")}), {
            "outcome":"器材偏好","group":"年龄层"}
    if kind=="bayes_t":
        return pd.DataFrame({"初次称重（克）":outcome,"再次称重（克）":outcome+rng.normal(.6,.72,n)}),{
            "variables":["再次称重（克）","初次称重（克）"]}
    if kind=="bayes_anova":
        shifts=np.select([trend=="加强",trend=="加速"],[-1,-3],default=0)
        return pd.DataFrame({"包装线":trend,"包裹耗时（秒）":outcome+shifts}),{"outcome":"包裹耗时（秒）","group":"包装线"}
    if kind=="bayes_corr":
        return pd.DataFrame({"每日运动时间（分钟）":35+6*x,"步频（步/分）":85+5*x+3*z}),{"variables":["每日运动时间（分钟）","步频（步/分）"]}
    return pd.DataFrame({"负荷（%）":50+9*x,"环境温度（℃）":22+4*z,"设备温度（℃）":40+outcome}),{
        "outcome":"设备温度（℃）","predictors":["负荷（%）","环境温度（℃）"]}


def latent_case(kind,rng):
    group=np.repeat([0,1,2],65)
    rng.shuffle(group)
    means=np.array([[25,5,1.8],[45,11,3.3],[68,18,5.2]])
    data=means[group]+rng.normal(0,1,(len(group),3))*[4.2,1.7,.6]
    if kind=="latent_lpa":
        frame=pd.DataFrame(data,columns=["每日学习时长（分钟）","每周笔记条数","每周复习次数"])
    else:
        probs=np.array([[.13,.2,.19,.22],[.79,.22,.62,.26],[.81,.86,.76,.82]])[group]
        indicators=rng.random(probs.shape)<probs
        frame=pd.DataFrame(np.where(indicators,"是","否"),columns=["主动复习","课前预习","参加答疑","完成练习"])
    return frame,{"variables":frame.columns.to_list(),"options":{"max_classes":3}}


def mixed_case(kind,rng):
    n_groups,n_items=16,12
    clusters=np.repeat(np.arange(n_groups),n_items)
    x,z=rng.normal(0,1,(2,len(clusters)))
    intercept=rng.normal(0,.8,n_groups)[clusters]
    level=1.2*x-.4*z+intercept
    if kind=="mixed_lmm":
        frame=pd.DataFrame({"班级编号":[f"班{item+1:02d}" for item in clusters],"练习时数":6+1.8*x,
            "起始成绩":70+7*z,"结业成绩":75+4*level+rng.normal(0,2,len(clusters))})
        return frame,{"outcome":"结业成绩","predictors":["练习时数","起始成绩"],"group":"班级编号"}
    frame=pd.DataFrame({"门店编号":[f"店{item+1:02d}" for item in clusters],"服务评分":7+1.1*x,
        "等候时间（分钟）":12+4*z,"再次订购":rng.binomial(1,1/(1+np.exp(-level)))})
    return frame,{"outcome":"再次订购","predictors":["服务评分","等候时间（分钟）"],"group":"门店编号"}


def qc_case(kind,rng):
    n=90
    names=["烘焙温度（℃）","加压量（bar）","风速（m/s）"]
    x=np.array(list(product((-1.,0.,1.),repeat=3)))
    if kind=="qc_taguchi_fit":
        x=np.tile(orthogonal_array("l9",3)-2,(3,1))
    elif kind=="qc_augment":
        x=np.array(list(product((-1.,1.),repeat=3)))
    factors=pd.DataFrame(x*np.array([20,1,1])+[150,3,2],columns=names)
    factors["出品量"]=60+3*x[:,0]-1.8*x[:,1]-4*(x[:,0]**2+x[:,1]**2)+.8*x[:,0]*x[:,1]+rng.normal(0,1,len(x))
    factors["单位能耗"]=10+1.7*x[:,0]+1.5*x[:,2]+.7*x[:,1]**2+rng.normal(0,.32,len(x))
    if kind in {"qc_rsm","qc_screen","qc_multi"}:
        fields={"predictors":names}
        if kind=="qc_multi":
            fields["variables"]=["出品量","单位能耗"]
        else:
            fields["outcome"]="出品量"
        return factors,fields
    if kind in {"qc_augment","qc_diagnose"}:
        return factors,{"variables":names}
    if kind in {"qc_doe_anova","qc_taguchi_fit"}:
        factors["风门挡位"] = factors[names[2]].map({1.: "低挡", 2.: "中挡", 3.: "高挡"})
        return factors,{"outcome":"出品量","variables":[names[0],names[1],"风门挡位"]}
    if kind=="qc_mix_fit":
        proportions=np.repeat(simplex_grid(3,3),3,axis=0)
        frame=pd.DataFrame(proportions,columns=["主色颜料","辅助颜料","耐候颜料"])
        a,b,c=proportions.T
        frame["抗褪色评分"]=70*a+60*b+82*c+14*a*c+4*a*b+rng.normal(0,.7,len(a))
        return frame,{"outcome":"抗褪色评分","predictors":frame.columns[:3].to_list()}
    if kind=="qc_nonlinear":
        t=np.linspace(0,12,70)
        y=4.6*np.exp(-.29*t)+1.4+rng.normal(0,.12,len(t))
        return pd.DataFrame({"观察时长（分）":t,"相对室温差（℃）":y}),{"outcome":"相对室温差（℃）","predictors":["观察时长（分）"]}
    if kind=="qc_block_anova":
        treatments=np.tile(["无肥","有机肥","复合肥"],12)
        batch=np.repeat([f"地块{i+1}" for i in range(12)],3)
        y=40+np.repeat(rng.normal(0,5,12),3)+np.tile([0,2,4],12)+rng.normal(0,1.8,36)
        return pd.DataFrame({"施肥方式":treatments,"试验区组":batch,"抽样亩产（百公斤）":y}), {
            "outcome":"抽样亩产（百公斤）","group":"施肥方式","batch":"试验区组"}
    if kind=="qc_msa":
        rows=[]
        part_values=rng.normal(25,.18,10)
        for a,b,repeat in product(range(10),range(3),range(3)):
            rows.append((f"零件{a+1}",f"评测员{b+1}",repeat+1,part_values[a]+.016*b+rng.normal(0,.028)))
        return pd.DataFrame(rows,columns=["零件编号","评测员","重复次序","实测尺寸（mm）"]),{
            "outcome":"实测尺寸（mm）","group":"零件编号","batch":"评测员","options":{"spec_width":1.}}
    if kind=="qc_mood":
        groups=np.repeat(["甲工位","乙工位","丙工位"],30)
        y=22+np.repeat([0,2,4],30)+rng.gamma(2,3,n)
        return pd.DataFrame({"工位":groups,"处理耗时（秒）":y}),{"outcome":"处理耗时（秒）","group":"工位"}
    if kind=="qc_tost":
        y=25+rng.normal(0,.19,n)
        return pd.DataFrame({"卡尺直径（mm）":y,"数显直径（mm）":y+rng.normal(.02,.09,n)}), {
            "variables":["卡尺直径（mm）","数显直径（mm）"],"options":{"lower":-.10,"upper":.10}}
    outcome="灌装重量（克）" if kind=="qc_control" else "零件直径（mm）"
    y=(250 if kind=="qc_control" else 25)+rng.normal(0,.11,n)
    if kind=="qc_control":
        y[62]+=.7
    frame=pd.DataFrame({"采样次序":np.arange(1,n+1),outcome:y})
    fields={"outcome":outcome}
    if kind in {"qc_control","qc_capability"}:
        fields["time"]="采样次序"
        fields["options"]={"subgroup":3} if kind=="qc_control" else {"lower":24.6,"upper":25.4}
    return frame,fields


def make_special_lesson(kind):
    method=SPECIAL[kind]
    rng=np.random.default_rng(crc32(kind.encode("ascii")))
    title=TITLES[kind]
    family=kind.split("_",1)[0]
    if not method.fields:
        if family=="power":
            frame=pd.DataFrame({"方案阶段":["小规模试算","预定计划","扩大入组"],"计划样本量":[60,102,150]})
            fields={"options":{"sample_n":102}} if kind=="power_anova" else {}
            observation="此表是研究设计参考。方法从参数区读取效应量、样本量和其他设计假设。"
        else:
            frame=pd.DataFrame({"拟安排因素":["温度","压力","时间"],"工程水平说明":["低温 / 高温","低压 / 高压","短时 / 长时"]})
            fields={}
            observation="此表记录试验规划。运行后生成编码运行表，可按实际工程水平开展试验。"
    else:
        frame,fields={"meta":meta_case,"fin":finance_case,"bayes":bayes_case,"latent":latent_case,
                      "mixed":mixed_case,"qc":qc_case}[family](kind,rng)
        observation={
            "meta":"每行是一项独立研究，仅录入研究级汇总量。",
            "fin":"每行对应一个交易周期，收益率使用小数。",
            "bayes":"每行是一个观测。配对案例在同一行保存两次测量。",
            "latent":"每行是一名学习者。各列记录不同的学习习惯或连续特征。",
            "mixed":"每行是一个群组内的记录。群组标识相同表示共享这一群组。",
            "qc":"每行是一次测量或执行记录。列名给出实际工艺和单位。",
        }[family]
    plan=AnalysisPlan(kind=kind,outcome=fields.pop("outcome",""),design="independent",
                      duplicates_acknowledged=True,question=title,**fields)
    previous={}
    for role,(_,_,_,requirement) in method.fields.items():
        names=getattr(plan,role)
        for name in [names] if isinstance(names,str) and names else names or []:
            if requirement in {"numeric","time"}:
                previous[name]={"level":"连续","level_manual":True,"answer_kind":"单值","answer_kind_manual":True}
    book=infer_dictionary(frame,previous)
    return Lesson(title,method.description,observation,method.description,frame,book,plan)
