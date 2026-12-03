"""Dispatch specialist procedures and build the same plots for preview and export."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .analysis_options import method_options
from .catalog import method_path
from .special_catalog import DESIGN_GENERATORS, SPECIAL
from .special_design import augment_design, generate_design
from .special_evidence import meta_analysis, power_calculation
from .special_models import bayes, finance, latent, mixed
from .special_quality import equivalence, factorial, fitted_design, gauges, mood, nonlinear, process
from .suite import need


SPECIFIC = {
    "qc_plot": process, "qc_control": process, "qc_capability": process, "qc_tost": equivalence,
    "qc_msa": gauges, "qc_mood": mood, "qc_nonlinear": nonlinear, "qc_augment": augment_design,
    "qc_diagnose": fitted_design, "qc_screen": fitted_design, "qc_rsm": fitted_design,
    "qc_multi": fitted_design, "qc_mix_fit": fitted_design, "qc_doe_anova": factorial,
    "qc_block_anova": factorial, "qc_taguchi_fit": factorial,
}
FAMILIES = {"meta":meta_analysis,"fin":finance,"bayes":bayes,"latent":latent,"mixed":mixed}


def run_special(frame, plan):
    from .analysis import AnalysisResult

    method = SPECIAL[plan.kind]
    options = {spec.key:spec.default for spec in method_options(plan.kind)} | plan.options
    result=AnalysisResult(method_path(plan.kind),len(frame),0,0)
    if plan.kind.startswith("power_"):
        power_calculation(plan,options,result)
        result.notes.append("功效分析仅读取设计参数。")
        return result
    if plan.kind in DESIGN_GENERATORS:
        generate_design(plan,options,result)
        result.notes.append("生成的是计划运行表，须用实际因素名称和物理水平替换编码后实施。")
        return result
    fields=[]
    numeric=[]
    for role,(label,minimum,maximum,requirement) in method.fields.items():
        value=getattr(plan,role)
        names=[value] if isinstance(value,str) and value else value or []
        need(minimum<=len(names)<=maximum,f"「{label}」需要选择 {minimum}–{maximum} 列。")
        fields.extend(names)
        if requirement in {"numeric","flag","event_count"}:
            numeric.extend(names)
    need(len(fields)==len(set(fields)) and all(name in frame for name in fields),"请选择数据表中互不重复的字段。")
    selected=frame[fields].copy()
    for name in numeric:
        converted=pd.to_numeric(selected[name],errors="coerce")
        need(not (converted.isna() & selected[name].notna()).any(),f"「{name}」须为可计算的数值列。")
        selected[name]=converted
    selected=selected.replace([np.inf,-np.inf],np.nan)
    separate=(plan.kind=="bayes_t" and options["comparison"]=="independent") or (
        plan.kind=="qc_tost" and not options["paired"])
    if options["missing_rows"]=="require" or plan.kind in {"fin_returns","fin_event","fin_performance","fin_factor","qc_control","qc_capability"}:
        need(not selected.isna().any(axis=None), "该口径不允许所需字段有缺失或非有限值。请先整理测量或时间序列。")
    data=selected.dropna(how="all" if separate else "any")
    need(len(data)>=2,"至少需要两条有效记录。")
    result.n_used=len(data)
    result.n_dropped=len(frame)-len(data)
    result.plot_data=data
    runner=SPECIFIC.get(plan.kind) or FAMILIES[plan.kind.split("_",1)[0]]
    runner(data,plan,options,result)
    if result.n_dropped:
        result.warnings.append(f"记录筛选排除了 {result.n_dropped} 行。")
    return result


def specialist_chart(plan,result):
    """Select a chart from the computed result structure."""
    tables=result.tables
    color=plan.chart_color or "#896936"
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    if "研究效应" in tables:
        data=pd.concat([tables["研究效应"],tables["合并效应"].rename(columns={"模型":"研究"})],ignore_index=True)
        rows=np.arange(len(data))
        ax.errorbar(data["效应"],rows,xerr=[data["效应"]-data["区间下限"],data["区间上限"]-data["效应"]],
                    fmt="o",capsize=3,color=color)
        ax.set_yticks(rows,data["研究"])
        ax.invert_yaxis()
        scale=tables["合并效应"]["尺度"].iloc[0]
        if scale in {"OR","RR","HR"}:
            ax.set_xscale("log")
            ax.axvline(1,color="gray",linestyle="--")
        elif scale in {"均值差","风险差","Hedges g","Pearson r"}:
            ax.axvline(0,color="gray",linestyle="--")
        ax.set_xlabel(scale)
    elif "样本量与功效" in tables:
        data=tables["样本量与功效"]
        ax.plot(data.iloc[:,0],data["功效"],"o-",color=color)
        ax.set(xlabel=data.columns[0],ylabel="功效",ylim=(0,1.02))
    elif "控制限与观测" in tables:
        data=tables["控制限与观测"]
        ax2=fig.add_subplot(212)
        ax.set_subplotspec(ax2.get_subplotspec().get_gridspec()[0,0])
        columns=[(ax,"测量统计量","中心线","下限","上限"),(ax2,"极差","极差中心","极差下限","极差上限")]
        for axis,key,center,lo,hi in columns:
            axis.plot(data["序号"],data[key],"o-",markersize=3,color=color)
            for field in (center,lo,hi):
                axis.axhline(data[field].iloc[0],color="gray",ls="--",lw=.8)
            axis.set_ylabel(key)
        ax2.set_xlabel("时间顺序 / 子组")
    elif plan.kind=="qc_plot":
        mode=plan.options.get("plot_kind","hist")
        y=result.plot_data[plan.outcome]
        if mode=="box":
            ax.boxplot(y,vert=False)
        elif mode=="ecdf":
            data=tables["累积分布"]
            ax.step(data["测量值"],data["累计比例"],where="post",color=color)
            ax.set_ylabel("经验累计比例")
        else:
            ax.hist(y,bins="auto",color=color)
            ax.set_ylabel("频数")
        ax.set_xlabel(plan.outcome)
    elif "拟合记录" in tables:
        data=tables["拟合记录"]
        x=data["横轴"] if "横轴" in data else np.arange(1,len(data)+1)
        ax.scatter(x,data["观测"],label="观测",color=color,s=15)
        ax.plot(x,data["拟合"],label="拟合",color="#476070")
        ax.legend()
    elif "后验密度" in tables:
        data=tables["后验密度"]
        ax.plot(data["参数"],data["密度"],color=color)
        ax.set(xlabel="Pearson r" if plan.kind=="bayes_corr" else "概率",ylabel="后验密度")
    elif "选中类别数" in result.metrics:
        data=tables["类别数比较"]
        ax.plot(data["类别数"],data["BIC"],"o-",color=color)
        selected=result.metrics["选中类别数"]
        ax.axvline(selected,ls="--",color="gray")
        ax.set(xlabel="类别数",ylabel="BIC")
    elif "净值与回撤" in tables:
        ax.plot(tables["净值与回撤"]["净值"],color=color)
        ax.set(xlabel="观察周期",ylabel="累计净值")
    elif "收益序列" in tables:
        data=tables["收益序列"]
        for name in plan.variables:
            ax.plot(np.arange(1,len(data)+1),data[name],label=name)
        ax.set(xlabel="观察周期",ylabel="单期收益率")
        if len(plan.variables)<=8:
            ax.legend()
    elif "事件期异常收益" in tables:
        data=tables["事件期异常收益"]
        ax.plot(data["相对事件日"],data["累计异常收益"],"o-",color=color)
        ax.axvline(0,color="gray",linestyle="--")
        ax.set(xlabel="相对事件日",ylabel="累计异常收益")
    elif "逐期损失" in tables:
        ax.hist(tables["逐期损失"]["损失"],bins="auto",color=color)
        ax.axvline(result.metrics["损失 VaR"],color="gray",linestyle="--",label="VaR")
        ax.legend()
    elif "过程规格" in tables:
        ax.hist(result.plot_data[plan.outcome],bins="auto",color=color)
        for bound in ("规格下限","规格上限"):
            ax.axvline(tables["过程规格"][bound].iloc[0],ls="--",label=bound)
        ax.legend()
    elif "试验运行表" in tables and "处理" in tables["试验运行表"]:
        data=tables["试验运行表"]
        first="区组" if "区组" in data else "行区组"
        counts=pd.crosstab(data[first],data["处理"])
        ax.imshow(counts,aspect="auto",cmap="YlOrBr",interpolation="nearest")
        ax.set(xticks=np.arange(len(counts.columns)),xticklabels=counts.columns,
               xlabel="处理",ylabel=first)
    else:
        data=next(iter(tables.values()))
        numeric=data.select_dtypes(include="number")
        if numeric.shape[1]>=2 and ("试验运行表" in tables or "候选条件" in tables or "增补运行" in tables):
            columns=[c for c in numeric if c!="运行号"][:2]
            if len(columns)==2:
                ax.scatter(data[columns[0]],data[columns[1]],color=color)
                ax.set(xlabel=columns[0],ylabel=columns[1])
        else:
            value_column=next((key for key in ("权重","估计","后验均值","信噪比") if key in numeric),None)
            labels=data.select_dtypes(exclude="number").columns
            if not value_column or labels.empty or len(data)<2:
                plt.close(fig)
                return None
            ax.scatter(data[value_column], data[labels[0]].astype(str), color=color)
            ax.set(xlabel=value_column, ylabel=str(labels[0]))
    ax.set_title(result.method)
    return fig
