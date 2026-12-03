from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.power import TTestIndPower

from research_agent.analysis import run_analysis
from research_agent.analysis_workflow import requested_methods
from research_agent.models import AnalysisPlan
from research_agent.special_design import paley_conference, orthogonal_array
from research_agent.special_quality import formula_function


def test_meta_weights_and_binding():
    frame = pd.DataFrame({"效应": [1., 4.], "误差": [1., 2.]})
    plan = AnalysisPlan(kind="meta_iv", outcome="", variables=list(frame), options={"meta_model": "fixed"})
    result = run_analysis(frame, plan)
    pooled = result.tables["合并效应"].iloc[0]
    assert pooled["效应"] == pytest.approx(1.6)
    assert pooled["区间上限"] == pytest.approx(1.6+stats.norm.ppf(.975)/np.sqrt(1.25))
    assert list(result.tables["研究效应"]["固定权重"]) == pytest.approx([.8,.2])
    assert requested_methods("Meta荟萃分析_一般倒方差", frame) == ["meta_iv"]
    assert "meta_corr" not in requested_methods("请计算相关系数", frame)


def test_power_matches_t_test_and_solves_integer_sample_size():
    plan = AnalysisPlan(kind="power_mean", outcome="", options={"solve":"n", "effect":.5, "target_power":.8})
    result = run_analysis(pd.DataFrame(),plan)
    n = result.metrics["观测数"]
    assert n % 2 == 0
    assert result.metrics["所选样本量功效"] == pytest.approx(TTestIndPower().power(.5,n/2,.05))
    assert result.metrics["所选样本量功效"] >= .8
    assert TTestIndPower().power(.5,(n-2)/2,.05,ratio=(n/2)/((n-2)/2)) < .8


def test_binomial_posterior_and_empirical_tail():
    frame = pd.DataFrame({"到访":[1]*7+[0]*3, "收益率":np.arange(-.05,.05,.01)})
    posterior = run_analysis(frame,AnalysisPlan(kind="bayes_prop",outcome="到访"))
    assert posterior.metrics["后验均值"] == pytest.approx(8/12)
    assert posterior.metrics["区间下限"] == pytest.approx(stats.beta(8,4).ppf(.025))
    risk = run_analysis(frame,AnalysisPlan(kind="fin_risk",outcome="收益率",options={"confidence":.8}))
    assert risk.metrics["损失 VaR"] == pytest.approx(.04)
    assert risk.metrics["损失 ES"] == pytest.approx(.045)


def test_experimental_design_invariants():
    c=paley_conference(5)
    np.testing.assert_allclose(c.T@c,5*np.eye(6))
    a=orthogonal_array("l9",4)
    for i,j in combinations(range(4),2):
        assert len(np.unique(a[:,[i,j]],axis=0))==9
    blank=pd.DataFrame()
    result=run_analysis(blank,AnalysisPlan(kind="qc_bibd",outcome="",options={"shuffle":False}))
    groups=result.tables["试验运行表"].groupby("区组")["处理"]
    pairs=[pair for _, t in groups for pair in combinations(sorted(t),2)]
    assert len(pairs)==len(set(pairs))==21
    result=run_analysis(blank,AnalysisPlan(kind="qc_doehlert",outcome=""))
    assert result.metrics["矩阵秩"]==result.metrics["模型参数数"]==10
    assert result.metrics["运行数"]==13


def test_custom_formula_and_paired_equivalence():
    fn,names=formula_function("a*exp(-b*x)+c")
    assert names==["a","b","c"] and fn(np.array([0,1]),3,1,2)[0]==5
    with pytest.raises(ValueError,match="公式仅允许"):
        formula_function("a+x[0]")
    x=np.arange(20,dtype=float)
    frame=pd.DataFrame({"卡尺":x,"数显":x+.02+.03*np.sin(x)})
    plan=AnalysisPlan(kind="qc_tost",outcome="",variables=list(frame),options={"lower":-.1,"upper":.1})
    result=run_analysis(frame,plan)
    assert bool(result.tables["等价判定"]["达到等价证据"].iloc[0])
    assert result.metrics["均值差"]==pytest.approx((frame["卡尺"]-frame["数显"]).mean())
