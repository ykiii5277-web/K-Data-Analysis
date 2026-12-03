"""Allowlisted statistical functions. All reported numbers originate here."""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from .data import numeric_columns
from .models import AnalysisPlan


class AnalysisError(ValueError):
    pass


@dataclass
class AnalysisResult:
    method: str
    n_input: int
    n_used: int
    n_dropped: int
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    plot_data: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)


def _unique(items):
    return list(dict.fromkeys(x for x in items if x is not None))


def required_columns(p):
    return _unique([p.outcome, p.group, *p.predictors, *p.covariates, p.batch, p.subject])


def validate_plan(df: pd.DataFrame, p: AnalysisPlan):
    if any(c not in p.covariates for c in p.categorical_covariates):
        raise AnalysisError("标注为类别的协变量必须先加入协变量选择。")
    missing = set(required_columns(p)) - set(df.columns)
    if missing:
        raise AnalysisError(f"字段不存在：{', '.join(sorted(missing))}")
    nums = numeric_columns(df)
    if p.outcome not in nums:
        raise AnalysisError("结果指标必须为数值列，请先检查字段类型。")
    if p.kind != "descriptive" and p.design == "unknown":
        raise AnalysisError("请先确认研究设计：独立样本或配对测量。")
    if df.duplicated().any() and not p.duplicates_acknowledged:
        raise AnalysisError("检测到完全重复行。请核实来源并确认保留，或修正原表后上传。")
    if p.group == p.outcome or p.outcome in p.predictors + p.covariates or p.batch == p.outcome:
        raise AnalysisError("结果指标不能同时作为分组、自变量、协变量或批次。")
    if len(p.predictors) != len(set(p.predictors)) or len(p.covariates) != len(set(p.covariates)):
        raise AnalysisError("变量选择存在重复。")
    if set(p.predictors) & set(p.covariates) or p.group in p.covariates or (p.batch and p.batch in p.covariates):
        raise AnalysisError("自变量、分组、协变量与批次不能重复选择。")
    if p.batch and (p.batch == p.group or p.batch in p.predictors):
        raise AnalysisError("批次不能与分组字段或自变量重复。")
    if p.subject and p.subject in _unique([p.outcome, p.group, *p.predictors, *p.covariates, p.batch]):
        raise AnalysisError("样本 ID 仅用于标识独立单位，不能兼作分析变量。")
    if p.kind == "group_comparison" and not p.group:
        raise AnalysisError("组间比较需要选择分组字段。")
    if p.kind == "regression" and not p.predictors:
        raise AnalysisError("线性回归至少需要一个数值自变量。")
    if p.kind == "correlation" and len(p.predictors) != 1:
        raise AnalysisError("相关分析需要选择一个数值自变量。")
    if any(c not in nums for c in p.predictors):
        raise AnalysisError("首版自变量需为数值列；类别变量请放入协变量或批次。")
    if p.kind in ("correlation", "descriptive") and (p.covariates or p.batch):
        raise AnalysisError("描述统计与简单相关分析不支持协变量调整，请使用线性回归。")
    if p.kind in ("correlation", "regression") and p.group:
        raise AnalysisError("当前分析不使用分组字段；类别调整请放入协变量。")
    if p.kind in ("descriptive", "group_comparison") and p.predictors:
        raise AnalysisError("当前分析不使用自变量，请清空选择。")
    if p.design == "paired" and p.kind != "descriptive":
        if p.kind != "group_comparison" or not p.subject or p.covariates or p.batch:
            raise AnalysisError("首版配对推断仅支持有样本 ID 的两条件配对 t 检验，不支持批次/协变量调整。其他重复测量需混合效应模型。")
    if p.kind != "descriptive" and p.design == "independent" and p.subject:
        ids = df[p.subject]
        if ids.isna().any():
            raise AnalysisError("样本 ID 含缺失值，无法核实独立性。请补齐后重试。")
        if ids.duplicated().any():
            raise AnalysisError("同一样本 ID 出现多行，不能按独立样本分析。请核实配对/重复测量设计。")


def _summary(s, alpha, *, quartiles=True):
    n = len(s)
    mean = float(s.mean())
    sd = float(s.std(ddof=1)) if n > 1 else np.nan
    margin = float(stats.t.ppf(1-alpha/2, n-1) * sd / np.sqrt(n)) if n > 1 else np.nan
    summary = {"n": n, "均值": mean, "标准差": sd, "中位数": float(s.median())}
    if quartiles:
        summary.update(Q1=float(s.quantile(.25)), Q3=float(s.quantile(.75)))
    return dict(summary, 均值CI下限=mean-margin, 均值CI上限=mean+margin)


def _normality(values, result, name):
    if 3 <= len(values) <= 5000 and np.ptp(values) > 0:
        p = float(stats.shapiro(values).pvalue)
        result.diagnostics[f"{name} Shapiro-Wilk p"] = p
        if p < .05:
            result.warnings.append(f"{name}的正态性检验 p={p:.4g}；请结合分布和 Q-Q 图评估模型条件。")
    elif len(values) > 5000:
        result.notes.append(f"{name}超过 5,000 个观测，未运行 Shapiro-Wilk 检验。")


def _hedges(a, b):
    dof = len(a) + len(b) - 2
    pooled = np.sqrt(((len(a)-1)*np.var(a, ddof=1)+(len(b)-1)*np.var(b, ddof=1))/dof)
    return float((1-3/(4*dof-1))*(np.mean(a)-np.mean(b))/pooled) if pooled > 0 else np.nan


def _welch(a, b, alpha, *, equal_var=False, alternative="two-sided"):
    test = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    ci = test.confidence_interval(confidence_level=1-alpha)
    return {"均值差": float(np.mean(a)-np.mean(b)), "t": float(test.statistic),
            "自由度": float(test.df), "p": float(test.pvalue),
            "差值CI下限": float(ci.low), "差值CI上限": float(ci.high), "Hedges g": _hedges(a, b)}


def _model(data, p, r):
    design = pd.DataFrame({"截距": np.ones(len(data))}, index=data.index)
    group_terms = []
    levels_table = []
    categorical = set(_unique([p.group, p.batch, *p.categorical_covariates]))
    for c in _unique([p.group, *p.predictors, *p.covariates, p.batch]):
        if c in categorical or c not in numeric_columns(data):
            if data[c].nunique() < 2:
                raise AnalysisError(f"类别字段“{c}”在有效数据中只有一个水平，无法调整。")
            if data[c].nunique() > 30:
                raise AnalysisError(f"类别字段“{c}”超过 30 个水平，首版请先核实是否误选 ID。")
            if data[c].astype(str).nunique() != data[c].nunique():
                raise AnalysisError(f"类别字段“{c}”中存在不同类型但相同文本的水平，请统一编码后重试。")
            # No formulas or eval: arbitrary column names never become executable code.
            dummies = pd.get_dummies(data[c].astype(str), prefix=c, prefix_sep=" = ", drop_first=True, dtype=float)
            if c == p.group:
                group_terms = list(dummies.columns)
            design = pd.concat([design, dummies], axis=1)
            levels = sorted(data[c].astype(str).unique())
            r.notes.append(f"类别变量 {c} 的参考水平：{levels[0]}。")
            counts = data[c].astype(str).value_counts()
            levels_table.extend({"变量": c, "水平": level, "有效记录数": int(counts[level]),
                                 "参考水平": "是" if level == levels[0] else ""} for level in levels)
        else:
            design[c] = data[c].astype(float)
    if design.columns.duplicated().any():
        raise AnalysisError("模型展开后的变量名冲突，请简化字段名。")
    if len(data) <= design.shape[1] + 2:
        raise AnalysisError("有效样本不足以拟合当前模型，请增加样本或减少变量。")
    if np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]:
        raise AnalysisError("模型存在完全共线性：批次可能与实验组完全重合，或变量重复/恒定；无法分离这些效应。")
    covariance = p.options.get("covariance", "HC3")
    model = sm.OLS(data[p.outcome].astype(float), design)
    fitted = model.fit()
    pinv = model.pinv_wexog
    leverage = np.einsum("ij,ji->i", design.to_numpy(), pinv)
    saturated = 1 - leverage <= 1e-10 if covariance in {"HC2", "HC3"} else np.zeros(len(data), dtype=bool)
    supported = np.ones(design.shape[1], dtype=bool)
    if saturated.any():
        # A contrast can use the nonsaturated part only when its weights on all
        # saturated observations are zero. Removing those rows for all contrasts
        # without checking their weights would fabricate standard errors.
        tolerance = 1e-10 * np.max(np.abs(pinv), axis=1)
        supported = (np.abs(pinv[:, saturated]) <= tolerance[:, None]).all(axis=1)
        keep = ~saturated
        power = 2 if covariance == "HC3" else 1
        scale = np.square(np.asarray(fitted.resid)[keep]) / (1 - leverage[keep])**power
        weights = pinv[:, keep]
        cov = (weights * scale) @ weights.T
        r.diagnostics["杠杆值接近 1 的记录数"] = int(saturated.sum())
    else:
        fitted = model.fit(cov_type=covariance, use_t=True)
        cov = np.asarray(fitted.cov_params())
    variance = cov.diagonal()
    supported &= np.isfinite(variance) & (variance > 0)
    if not supported.all():
        blocked = "、".join(design.columns[~supported])
        r.warnings.append(f"{covariance} 推断不可用的系数：{blocked}。保留点估计，其标准误、检验和区间留空。")
    estimates = fitted.params.to_numpy()
    errors = np.sqrt(np.where(supported, variance, np.nan))
    t = estimates / errors
    margin = stats.t.ppf(1 - p.alpha / 2, fitted.df_resid) * errors
    r.tables["回归系数"] = pd.DataFrame({"变量": design.columns, "系数": fitted.params.to_numpy(),
        f"{covariance}标准误": errors, "t": t, "p": 2 * stats.t.sf(abs(t), fitted.df_resid),
        "CI下限": estimates - margin, "CI上限": estimates + margin})
    if levels_table:
        levels = pd.DataFrame(levels_table)
        r.tables["回归类别与样本量"] = levels
        for variable, rows in levels.groupby("变量", sort=False):
            counts = rows["有效记录数"]
            r.notes.append(f"回归纳入「{variable}」的 {len(rows)} 个类别，每类 {counts.min()}–{counts.max()} 条有效记录。")
            if int(counts.min()) < 5:
                r.warnings.append(f"「{variable}」中有 {int((counts < 5).sum())} 个类别不足 5 条，涉及这些水平的估计精度有限。")
    r.metrics.update({"R²": float(fitted.rsquared), "调整R²": float(fitted.rsquared_adj),
                      "残差自由度": float(fitted.df_resid)})
    r.diagnostics["设计矩阵条件数"] = float(np.linalg.cond(design.to_numpy()))
    if r.diagnostics["设计矩阵条件数"] > 1000:
        r.warnings.append("设计矩阵条件数较高，请检查量纲与多重共线性。")
    _normality(fitted.resid, r, "回归残差")
    try:
        bp = het_breuschpagan(fitted.resid, design)[1]
        r.diagnostics["Breusch-Pagan p"] = float(bp)
    except (ValueError, np.linalg.LinAlgError):
        r.notes.append("未能计算 Breusch-Pagan 诊断。")
    r.plot_data = pd.DataFrame({"拟合值": fitted.fittedvalues, "残差": fitted.resid,
                               "观测值": data[p.outcome]}, index=data.index)
    if p.kind == "group_comparison":
        columns = design.columns.get_indexer(group_terms)
        group_cov = cov[np.ix_(columns, columns)]
        if supported[columns].all() and np.isfinite(group_cov).all() and np.linalg.matrix_rank(group_cov) == len(columns):
            beta = estimates[columns]
            f = float(beta @ np.linalg.solve(group_cov, beta)) / len(columns)
            r.metrics.update({"组别总体F": f, "p": float(stats.f.sf(f, len(columns), fitted.df_resid)),
                              "分子自由度": len(columns), "分母自由度": float(fitted.df_resid)})
            r.notes.append(f"组别总体检验采用 {covariance} 协方差的联合 Wald F 检验。")
        else:
            r.warnings.append("至少一个分组对比的稳健协方差无法估计，未报告组别总体 Wald 检验。")
        r.notes.append("系数为参考组差值。描述统计使用原始值，未作协变量调整。")
        r.warnings.append("协变量模型假定效应可加、斜率相同；首版未拟合交互项。调整后的关联不等于因果效应。")


def run_analysis(df: pd.DataFrame, p: AnalysisPlan, *, codebook=None) -> AnalysisResult:
    if codebook is not None:
        from .analysis_types import ADJUSTED_MODELS, categorized_covariates, prepare_variable_data
        df=prepare_variable_data(df,p,codebook)
        if p.kind in ADJUSTED_MODELS:
            p=p.model_copy(update={"categorical_covariates":categorized_covariates(p.covariates,codebook)})
    from .special_catalog import SPECIAL
    if p.kind in SPECIAL:
        from .special_runtime import run_special
        return run_special(df,p)
    from .suite import SUITE, run_suite
    if p.kind in SUITE or (p.kind=="descriptive" and p.variables):
        return run_suite(df, p)
    from .advanced import EXTENDED, run_extended
    if p.kind in EXTENDED:
        return run_extended(df, p)
    validate_plan(df, p)
    selected = required_columns(p)
    # ID is checked separately; it is required for paired, not for descriptive summaries.
    if p.subject and p.design != "paired":
        selected.remove(p.subject)
    data = df[selected].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if p.options.get("missing_rows") == "require" and len(data) != len(df):
        raise AnalysisError("所选字段有缺失或非有限值，已按设置停止计算。")
    r = AnalysisResult("", len(df), len(data), len(df)-len(data))
    r.notes.extend(["仅对本次分析所需字段进行完整案例筛选；不填补缺失值，非有限数值按缺失处理。",
                    "未自动删除重复行或异常值。置信区间水平为 1 − α，检验方向由各分析设置。"])
    if not len(data):
        raise AnalysisError("选定字段筛选后没有完整有效记录。")
    if r.n_dropped:
        r.warnings.append(f"因所需字段缺失或非有限值排除 {r.n_dropped} 行；若缺失并非随机，结果可能有偏。")
    if p.unit == "未提供" or not p.unit.strip():
        r.warnings.append("指标单位未提供；请核实原表中同一字段的单位一致。")
    if not p.subject and p.kind != "descriptive":
        r.warnings.append("未提供样本 ID，独立性依据为你的研究设计确认，程序无法核验。")
    if df.duplicated().any():
        r.warnings.append("本次计算保留了完全重复行，可能影响有效样本量与推断。")
    groups = list(data.groupby(p.group, sort=True, observed=True)) if p.group else [("全部", data)]
    if len(groups) > 30:
        raise AnalysisError("分组超过 30 个水平，请检查是否误选样本 ID。")
    r.tables["描述统计"] = pd.DataFrame([{"分组": str(label), **_summary(d[p.outcome], p.alpha, quartiles=p.options.get("quartiles", True))} for label, d in groups])
    r.plot_data = data.copy()
    if p.kind == "descriptive":
        r.method = "描述统计（均值 t 区间）"
        if p.design != "independent" or (p.subject and df[p.subject].duplicated().any()):
            r.warnings.append("尚未确认独立观测，描述表仅汇总记录；已隐藏依赖独立性的均值置信区间。")
            r.tables["描述统计"] = r.tables["描述统计"].drop(columns=["均值CI下限", "均值CI上限"])
        return r
    if len(data) < 4:
        raise AnalysisError("有效记录不足 4 条，首版不进行统计推断。")
    if data[p.outcome].nunique() < 2:
        raise AnalysisError("结果指标为常数，不能进行统计推断。")
    if p.kind == "group_comparison":
        if len(groups) < 2:
            raise AnalysisError("有效数据只有一个实验组，无法比较。")
        if p.design == "independent" and any(len(d) < 3 for _, d in groups):
            raise AnalysisError("每组至少需要 3 条有效记录。")
        if p.design == "paired":
            if len(groups) != 2:
                raise AnalysisError("配对 t 检验要求恰好两个条件；多时间点请使用重复测量模型。")
            if data.duplicated([p.subject, p.group]).any():
                raise AnalysisError("同一样本在同一条件有多条记录，请明确技术重复的聚合规则后再分析。")
            a_name, b_name = [g[0] for g in groups]
            wide = data.pivot(index=p.subject, columns=p.group, values=p.outcome).dropna()
            if len(wide) < 3:
                raise AnalysisError("完整配对少于 3 对，无法检验。")
            a, b = wide[a_name].to_numpy(), wide[b_name].to_numpy()
            diff = a-b
            if np.std(diff, ddof=1) == 0:
                raise AnalysisError("配对差值无变异，t 检验退化，无法可靠推断。")
            direction = p.options.get("alternative", "two-sided")
            test = stats.ttest_rel(a, b, alternative=direction)
            ci = test.confidence_interval(1-p.alpha)
            r.method = "两条件配对 t 检验"
            r.n_used, r.n_dropped = 2*len(wide), len(df)-2*len(wide)
            r.metrics = {"完整配对数": len(wide), "均值差": float(diff.mean()), "t": float(test.statistic),
                         "自由度": float(test.df), "p": float(test.pvalue), "差值CI下限": float(ci.low),
                         "差值CI上限": float(ci.high), "Cohen dz": float(diff.mean()/diff.std(ddof=1))}
            r.tables["描述统计"] = pd.DataFrame([{"分组": str(g), **_summary(wide[g], p.alpha)} for g in [a_name, b_name]])
            r.plot_data = data[data[p.subject].isin(wide.index)].copy()
            r.notes.append(f"差值方向：{a_name} − {b_name}，备择方向：{direction}。仅使用完整配对，已排除不完整配对及字段缺失共 {r.n_dropped} 行。")
            _normality(diff, r, "配对差值")
        elif p.covariates or p.batch:
            r.method = f"协变量调整线性模型（{p.options.get('covariance', 'HC3')}）"
            _model(data, p, r)
        else:
            arrays = [g[1][p.outcome].to_numpy(dtype=float) for g in groups]
            if any(len(a) < 3 for a in arrays):
                raise AnalysisError("每组至少需要 3 条有效记录。")
            if any(np.var(a, ddof=1) == 0 for a in arrays):
                raise AnalysisError("至少一组的指标方差为零，Welch 检验退化，请检查数据。")
            if len(groups) == 2:
                equal_variance = p.options.get("equal_variance", False)
                direction = p.options.get("alternative", "two-sided")
                r.method = "合并方差独立样本 t 检验" if equal_variance else "Welch 独立样本 t 检验"
                r.metrics = _welch(*arrays, p.alpha, equal_var=equal_variance, alternative=direction)
                r.notes.append(f"备择方向：{direction}。")
                r.notes.append(f"差值与 Hedges g 方向：{groups[0][0]} − {groups[1][0]}。Hedges g 使用合并标准差，无单独置信区间。")
            else:
                adjustment = p.options.get("adjustment", "holm")
                correction_label = {"holm": "Holm", "bonferroni": "Bonferroni", "fdr_bh": "BH"}[adjustment]
                r.method = f"Welch 单因素方差分析 + 两两 Welch / {correction_label} 校正"
                test = anova_oneway(arrays, use_var="unequal", welch_correction=True)
                r.metrics = {"F": float(test.statistic), "p": float(test.pvalue),
                             "分子自由度": float(test.df_num), "分母自由度": float(test.df_denom)}
                comparisons = []
                for i, j in combinations(range(len(groups)), 2):
                    comparisons.append({"比较": f"{groups[i][0]} − {groups[j][0]}", **_welch(arrays[i], arrays[j], p.alpha)})
                pairwise = pd.DataFrame(comparisons)
                pairwise[f"{correction_label}校正p"] = multipletests(pairwise["p"], alpha=p.alpha, method=adjustment)[1]
                r.tables["两两比较"] = pairwise
                overall = data[p.outcome].mean()
                ss_total = ((data[p.outcome]-overall)**2).sum()
                r.metrics["描述性η²（未调整）"] = float(sum(len(a)*(a.mean()-overall)**2 for a in arrays)/ss_total)
                r.notes.append(f"两两比较的 p 值在本次指标的全部组对内作 {correction_label} 校正。差值区间为逐项区间，未经多重比较校正；η²仅为原始组别方差比例。")
            r.diagnostics["Levene中位数检验p"] = float(stats.levene(*arrays, center="median").pvalue)
            for (label, _), values in zip(groups, arrays):
                _normality(values, r, str(label))
            r.notes.append("Welch 方法允许组间方差不同，仍依赖独立观测及适当的分布条件；诊断检验不自动替代研究判断。")
    elif p.kind == "correlation":
        x, y = data[p.predictors[0]].to_numpy(float), data[p.outcome].to_numpy(float)
        if np.ptp(x) == 0:
            raise AnalysisError("自变量为常数，无法计算相关。")
        if p.correlation_method == "pearson":
            test = stats.pearsonr(x, y)
            ci = test.confidence_interval(1-p.alpha)
            r.method = "Pearson 相关（Fisher z 置信区间）"
            lo, hi = float(ci.low), float(ci.high)
            _normality(x, r, p.predictors[0])
            _normality(y, r, p.outcome)
        else:
            test = stats.spearmanr(x, y)
            r.method = "Spearman 秩相关（渐近 p 值）"
            lo, hi = np.nan, np.nan
            if len(x) <= 5000:
                rng = np.random.default_rng(p.seed)
                samples = []
                reps = p.options.get("spearman_reps", 1000)
                for _ in range(reps):
                    idx = rng.integers(0, len(x), len(x))
                    if np.ptp(x[idx]) and np.ptp(y[idx]):
                        samples.append(float(stats.spearmanr(x[idx], y[idx]).statistic))
                if len(samples) >= .9 * reps:
                    lo, hi = np.quantile(samples, [p.alpha/2, 1-p.alpha/2]).tolist()
                    r.notes.append(f"Spearman 区间采用 {reps:,} 次配对重抽样的百分位 bootstrap；随机种子已记录。")
                else:
                    r.warnings.append("太多 bootstrap 重抽样为常数，未能估计 Spearman 区间。")
            else:
                r.warnings.append("有效样本超过 5,000，首版省略 Spearman bootstrap 区间以控制运行时间。")
            if len(x) < 500:
                r.warnings.append("小样本 Spearman 渐近 p 值可能不够准确；正式推断可补充置换检验。")
        r.metrics = {"相关系数": float(test.statistic), "p": float(test.pvalue), "CI下限": lo, "CI上限": hi}
        r.warnings.append("相关反映关联，不能据此推断因果；本分析未作混杂因素调整。")
    else:
        r.method = f"普通最小二乘线性回归（{p.options.get('covariance', 'HC3')}）"
        _model(data, p, r)
        r.warnings.append("回归假定线性、观测独立及正确的模型设定；协方差估计不能解决重复测量或遗漏混杂。")
    r.notes.append("本次 α 只适用于当前确认的分析。跨指标、多次尝试或探索性筛选的多重性需另行规划。")
    if "p" in r.metrics and not np.isfinite(r.metrics["p"]):
        raise AnalysisError("主检验未能产生有限的 p 值，请检查数值尺度、样本量与变异情况。")
    return r
