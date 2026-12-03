"""Study aggregation and prospective power calculations."""
import numpy as np
import pandas as pd
from scipy import special, stats

from .suite import need


def meta_inputs(data, plan, o):
    columns = [data[name].to_numpy(float) for name in plan.variables]
    key = plan.kind

    def sample_sizes(n, minimum):
        need((n >= minimum).all() and (n == np.floor(n)).all(), f"样本量必须为不小于 {minimum} 的整数。")

    if key == "meta_continuous":
        n1, m1, s1, n0, m0, s0 = columns
        sample_sizes(n1, 2)
        sample_sizes(n0, 2)
        need((s1 > 0).all() and (s0 > 0).all(), "两组标准差须大于零。")
        if o["effect_type"] == "smd":
            from statsmodels.stats.meta_analysis import effectsize_smd
            y, variance = effectsize_smd(m1, s1, n1, m0, s0, n0)
            return y, variance, "Hedges g", None
        return m1 - m0, s1*s1/n1 + s0*s0/n0, "均值差", None
    if key == "meta_binary":
        a, n1, c, n0 = columns
        sample_sizes(n1, 1)
        sample_sizes(n0, 1)
        need(((0 <= a) & (a <= n1) & (0 <= c) & (c <= n0) & (a == np.floor(a)) & (c == np.floor(c))).all(),
             "事件数须为不超过组总数的非负整数。")
        effect = o["effect_type"]
        need(effect == "rd" or not ((a+c == 0) | (n1+n0-a-c == 0)).any(),
             "两组都无事件或都发生事件的研究无法用于本方法的 RR/OR，请选风险差或另行核对。")
        b, d = n1-a, n0-c
        zero = (np.stack([a,b,c,d]) == 0).any(axis=0)
        need(o["zero_correction"] or not zero.any(), "存在零格，须确认是否使用 0.5 连续性校正。")
        a, b, c, d = (v + .5*zero for v in (a,b,c,d))
        if effect == "oratio":
            return np.log((a/b)/(c/d)), 1/a + 1/b + 1/c + 1/d, "OR", np.exp
        r1, r0 = a/(a+b), c/(c+d)
        if effect == "rd":
            return r1-r0, r1*(1-r1)/(a+b)+r0*(1-r0)/(c+d), "风险差", None
        return np.log(r1/r0), 1/a-1/(a+b)+1/c-1/(c+d), "RR", np.exp
    if key == "meta_proportion":
        x, n = columns
        sample_sizes(n, 1)
        need(((x >= 0) & (x <= n) & (x == np.floor(x))).all(), "事件数必须为不超过总数的整数。")
        edge = (x == 0) | (x == n)
        event, nonevent = x + .5*edge, n-x + .5*edge
        return np.log(event/nonevent), 1/event+1/nonevent, "合并率", special.expit
    if key == "meta_mean":
        n, mean, sd = columns
        sample_sizes(n, 2)
        need((sd > 0).all(), "标准差必须大于零。")
        return mean, sd*sd/n, "均值", None
    if key == "meta_corr":
        r, n = columns
        sample_sizes(n, 4)
        need((np.abs(r) < 1).all(), "Pearson r 必须严格介于 −1 与 1 之间。")
        return np.arctanh(r), 1/(n-3), "Pearson r", np.tanh
    y, se = columns
    need((se > 0).all(), "标准误必须大于零。")
    if key == "meta_ratio":
        need((y > 0).all(), "原尺度的 OR / HR 必须大于零。")
        return np.log(y), se**2, "HR" if o["ratio_type"] == "hr" else "OR", np.exp
    return y, se**2, "效应", None


def meta_analysis(data, plan, o, result):
    need(len(data) >= 2, "合并分析至少需要两项独立研究。")
    labels = data[plan.group].astype(str) if plan.group else pd.Series([f"研究 {i+1}" for i in range(len(data))])
    need(labels.is_unique, "研究标签须唯一。每项研究只能贡献一个独立估计。")
    if plan.kind == "meta_p":
        p = data[plan.variables[0]].to_numpy(float)
        need(((p > 0) & (p < 1)).all(), "p 值必须大于 0 且小于 1，可用原始精度提供很小的数。")
        combined = stats.combine_pvalues(p, method=o["p_method"])
        result.metrics.update({"合并统计量": combined.statistic, "合并 p": combined.pvalue})
        result.tables["研究 p 值"] = pd.DataFrame({"研究": labels.to_numpy(), "p": p})
        result.notes.append("合并 p 值检验所有输入研究的零假设，不估计合并效应大小。")
        return
    from statsmodels.stats.meta_analysis import combine_effects

    y, v, scale, transform = meta_inputs(data, plan, o)
    need(np.isfinite(y).all() and np.isfinite(v).all() and (v > 0).all(), "效应须有限且方差为正。")
    if transform is None:
        transform = lambda x: x
    k = len(y)
    pooled = combine_effects(y, v, method_re="iterated", alpha=plan.alpha)
    tau2 = max(0., float(pooled.tau2))
    q = max(0., float(pooled.q))
    result.metrics.update({"Q": q, "异质性 p": stats.chi2.sf(q,k-1),
                           "I²": max(0., (q-k+1)/q) if q else 0., "τ²（分析尺度）": tau2})
    critical = stats.norm.isf(plan.alpha/2)
    rows = []
    for kind, name, heterogeneity in (("fixed","固定效应",0.), ("random","随机效应（Paule–Mandel）",tau2)):
        if o["meta_model"] not in {"both",kind}:
            continue
        weight = 1/(v+heterogeneity)
        estimate = float(np.average(y, weights=weight))
        error = np.sqrt(1/weight.sum())
        rows.append({"模型": name, "尺度": scale, "效应": transform(estimate),
                     "区间下限": transform(estimate-critical*error), "区间上限": transform(estimate+critical*error)})
    result.tables["合并效应"] = pd.DataFrame(rows)
    result.tables["研究效应"] = pd.DataFrame({"研究": labels.to_numpy(), "效应": transform(y),
        "区间下限": transform(y-critical*np.sqrt(v)), "区间上限": transform(y+critical*np.sqrt(v)),
        "固定权重": (1/v)/(1/v).sum(), "随机权重": (1/(v+tau2))/(1/(v+tau2)).sum()})
    result.notes.append("固定模型按方差倒数加权。随机模型使用组间方差，对各模型报告正态近似区间。")
    if k < 5:
        result.warnings.append("研究数较少，异质性估计和随机效应区间可能不稳定。")


def two_sided_t_power(alpha, degrees, noncentrality):
    critical = stats.t.isf(alpha / 2, degrees)
    power = stats.nct.sf(critical, degrees, noncentrality) + stats.nct.cdf(-critical, degrees, noncentrality)
    if np.isfinite(power):
        return float(power)

    # 某些大样本下非中心 t 的尾概率返回 NaN。按卡方分母积分得到同一概率。
    from scipy.integrate import quad

    def conditional_power(quantile):
        boundary = critical * np.sqrt(stats.chi2.ppf(quantile, degrees) / degrees)
        return stats.norm.sf(boundary - noncentrality) + stats.norm.cdf(-boundary - noncentrality)

    return quad(conditional_power, 0., 1., epsabs=1e-9)[0]


def power_calculation(plan, o, result):
    from statsmodels.stats.power import FTestAnovaPower
    from statsmodels.stats.proportion import proportion_effectsize

    kind, alpha = plan.kind, plan.alpha
    unit = "观测数"
    lower = 4
    allocation = o.get("allocation", 1.)
    mode = o.get("mean_design", "independent")
    effect = o.get("effect")
    z = stats.norm.isf(alpha/2)
    two_groups = kind in {"power_ratio", "power_glm", "power_principles"} or (
        kind == "power_mean" and mode == "independent"
    )

    def arms(n):
        first = max(2, min(n-2, int(np.floor(n/(1+allocation)))))
        return first, n-first

    def normal_power(delta):
        return float(stats.norm.sf(z-delta)+stats.norm.cdf(-z-delta))

    if kind in {"power_principles","power_mean"}:
        if mode == "independent":
            def evaluate(n):
                a,b = arms(n)
                return two_sided_t_power(alpha, n-2, effect / np.sqrt(1/a + 1/b))
        else:
            unit = "配对数" if mode == "paired" else "观测数"

            def evaluate(n):
                return two_sided_t_power(alpha, n-1, effect * np.sqrt(n))
    elif kind == "power_anova":
        groups = o["groups"]
        lower = 2*groups

        def evaluate(n):
            return FTestAnovaPower().power(effect, n, alpha, k_groups=groups)
    elif kind == "power_ratio":
        p0,p1 = o["p0"],o["p1"]
        need(p0 != p1, "两组假设比例相同，无法设计检出比例差的样本量。")
        effect = abs(proportion_effectsize(p0,p1))

        def evaluate(n):
            a,b = arms(n)
            return normal_power(effect/np.sqrt(1/a+1/b))
    elif kind == "power_corr":
        effect = abs(np.arctanh(o["r"]))
        need(effect > 0, "假设相关系数需不同于零。")

        def evaluate(n):
            return normal_power(effect*np.sqrt(n-3))
    elif kind == "power_linear":
        predictors,tested = o["predictor_count"],o["tested_count"]
        need(tested <= predictors and o["r2_full"] > o["r2_base"], "完整模型 R² 必须大于缩减模型，检验变量数不能超过总数。")
        lower = predictors + 3
        effect = (o["r2_full"]-o["r2_base"])/(1-o["r2_full"])

        def evaluate(n):
            df_error = n-predictors-1
            return float(stats.ncf.sf(stats.f.isf(alpha,tested,df_error),tested,df_error,n*effect))
    else:
        p0,p1 = o["p0"],o["p1"]
        if o["glm_family"] == "poisson":
            p0,p1 = o["rate0"],o["rate1"]
            effect = abs(np.log(p1/p0))
            v0,v1 = 1/p0,1/p1
        else:
            effect = abs(special.logit(p1)-special.logit(p0))
            v0,v1 = 1/(p0*(1-p0)),1/(p1*(1-p1))
        need(effect > 0, "需为两组指定不同的比例或率。")

        def evaluate(n):
            a,b = arms(n)
            return normal_power(effect/np.sqrt(v0/a+v1/b))

    multiple = o["groups"] if kind == "power_anova" else 2 if two_groups and allocation == 1 else 1
    n = o["sample_n"]
    if o["solve"] == "n":
        lo = (lower+multiple-1)//multiple
        limit = 100000//multiple
        hi = lo
        while hi < limit and evaluate(hi*multiple) < o["target_power"]:
            lo = hi + 1
            hi = min(limit, hi*2)
        need(evaluate(hi*multiple) >= o["target_power"], "在总样本量 100,000 内达不到目标功效。")
        while lo < hi:
            mid = (lo+hi)//2
            if evaluate(mid*multiple) >= o["target_power"]:
                hi = mid
            else:
                lo = mid+1
        n = lo*multiple
    else:
        need(n >= lower and n % multiple == 0, f"样本量至少为 {lower}，等组设计的总数必须为组数的倍数。")
    grid = sorted({n, *(max(lower, int(n*f)//multiple*multiple) for f in (.5,.65,.8,1.25,1.5,2))})
    result.tables["样本量与功效"] = pd.DataFrame([{unit:i, "功效":float(evaluate(i))} for i in grid])
    result.metrics.update({unit: n, "所选样本量功效": float(evaluate(n)), "α": alpha, "分析效应量": effect})
    if two_groups:
        a,b = arms(n)
        result.tables["组别配置"] = pd.DataFrame({"组别":["第 1 组","第 2 组"],"人数":[a,b]})
    result.notes.append("按双侧假设或上尾 F 检验计算。研究实际功效依效应假设、样本流失和设计条件变化。")
