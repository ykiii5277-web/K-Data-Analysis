"""Additional, bounded statistical procedures for survey and research workflows."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from .data import numeric_columns

EXTENDED = {"frequency", "crosstab", "nonparametric", "wilcoxon", "friedman", "normality", "reliability", "pca", "factor_analysis", "logistic", "one_sample"}


def run_extended(df, p):
    from .analysis import AnalysisError, AnalysisResult, _normality
    columns = list(dict.fromkeys([x for x in [p.outcome, p.group, *p.predictors, *p.covariates, p.batch, p.subject, *p.variables] if x]))
    if any(c not in df for c in columns):
        raise AnalysisError("方案包含不存在的字段。")
    if len(columns) != len(set(columns)):
        raise AnalysisError("变量角色重复。")
    if p.outcome in p.predictors or p.outcome in p.covariates or p.group == p.outcome:
        raise AnalysisError("结果指标与解释变量不能重复。")
    if p.batch and p.batch in [p.outcome, *p.predictors, *p.covariates]:
        raise AnalysisError("批次不能兼作结果、自变量或协变量。")
    if set(p.predictors) & set(p.covariates) or len(p.predictors) != len(set(p.predictors)):
        raise AnalysisError("自变量与协变量重复。")
    if any(c not in p.covariates for c in p.categorical_covariates):
        raise AnalysisError("类别协变量必须在协变量选择中。")
    inferential = p.kind not in {"frequency", "normality", "reliability", "pca", "factor_analysis"}
    if inferential and p.design == "unknown":
        raise AnalysisError("请先确认独立或配对研究设计。")
    paired = p.kind in {"wilcoxon", "friedman"}
    if paired and (p.design != "paired" or not p.subject or not p.group):
        raise AnalysisError("配对方法要求配对设计、样本 ID 和条件字段。")
    if inferential and not paired and p.design != "independent":
        raise AnalysisError("该方法要求独立样本；重复测量请采用相应配对方法。")
    if df.duplicated().any() and not p.duplicates_acknowledged:
        raise AnalysisError("存在完全重复行，请先核实并确认保留或明确去重。")
    if p.subject and not paired and inferential:
        if df[p.subject].isna().any() or df[p.subject].duplicated().any():
            raise AnalysisError("样本 ID 缺失或重复，不能按独立样本推断。")
    if p.kind != "logistic" and (p.covariates or p.batch):
        raise AnalysisError("当前方法不支持批次/协变量调整，请清空这些字段或改用回归。")
    if not paired and p.kind not in {"crosstab", "nonparametric"} and p.group:
        raise AnalysisError("当前方法不使用分组字段。")
    if p.kind != "logistic" and p.predictors:
        raise AnalysisError("当前方法请通过“多变量 / 量表题项”选择变量，不使用回归自变量。")
    data = df[columns].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if p.options.get("missing_rows") == "require" and len(df) != len(data):
        raise AnalysisError("所选字段有缺失或非有限值，已按设置停止计算。")
    r = AnalysisResult("", len(df), len(data), len(df)-len(data), plot_data=data.copy())
    if len(data) < 3 and p.kind != "frequency":
        raise AnalysisError("完整有效记录少于 3 条。")
    r.notes = ["采用所需字段完整案例；不自动插补、不自动删除异常值。", "预处理日志、原题干及变量字典随复现包保存。"]
    if r.n_dropped:
        r.warnings.append(f"所需字段缺失/非有限值排除 {r.n_dropped} 行，请评估缺失机制。")
    if not p.subject and inferential:
        r.warnings.append("未提供样本 ID，独立性依赖研究设计确认，程序无法核验。")
    numeric_kinds = {"nonparametric", "wilcoxon", "friedman", "normality", "one_sample"}
    if p.kind in numeric_kinds and p.outcome not in numeric_columns(df):
        raise AnalysisError("该方法的结果指标需为数值列。")
    if p.kind == "frequency":
        r.method = "频数与有效百分比"
        for c in p.variables or [p.outcome]:
            counts = df[c].value_counts(dropna=False)
            if not p.options.get("include_missing", True):
                counts = counts[counts.index.notna()]
            if p.options.get("frequency_order") == "label":
                counts = counts.iloc[sorted(range(len(counts)), key=lambda index: str(counts.index[index]))]
            if len(counts) > 200:
                raise AnalysisError(f"{c} 超过 200 个取值，请先分组或使用数值描述统计。")
            valid_n = int(df[c].notna().sum())
            r.tables[f"频数_{c}"] = pd.DataFrame({"取值": ["（缺失）" if pd.isna(x) else str(x) for x in counts.index],
                "频数": counts.to_numpy(), "总百分比": counts.to_numpy()/len(df)*100,
                "有效百分比": [np.nan if pd.isna(x) else counts[x]/valid_n*100 for x in counts.index]})
        r.n_used, r.n_dropped = len(df), 0
        r.notes.append("各字段独立计数；有效百分比的分母排除该字段缺失，缺失是否显示由参数控制。")
    elif p.kind == "crosstab":
        if not p.group:
            raise AnalysisError("交叉表需要两个类别字段。")
        table = pd.crosstab(data[p.group], data[p.outcome])
        if min(table.shape) < 2 or max(table.shape) > 30:
            raise AnalysisError("两个类别字段分别需要 2–30 个有效水平。")
        chi, pv, dof, expected = stats.chi2_contingency(table, correction=p.options.get("yates", False))
        r.method = "Pearson 卡方独立性检验（无连续性校正）"
        r.metrics = {"χ²": float(chi), "自由度": int(dof), "p": float(pv),
                     "Cramér V": float(np.sqrt(chi/(len(data)*min(table.shape[0]-1, table.shape[1]-1)))),
                     "期望频数<5比例": float((expected < 5).mean())}
        r.tables["交叉计数"] = table.reset_index()
        r.tables["行百分比"] = (table.div(table.sum(axis=1), axis=0)*100).reset_index()
        r.tables["期望频数"] = pd.DataFrame(expected, index=table.index, columns=table.columns).reset_index()
        if table.shape == (2, 2):
            odds, fisher = stats.fisher_exact(table.to_numpy(), alternative="two-sided")
            r.metrics.update({"Fisher双侧p": float(fisher), "样本比值比": float(odds)})
        if (expected < 1).any() or (expected < 5).mean() > .2:
            r.warnings.append("期望频数偏小，卡方近似可能不可靠；2×2 表优先参考 Fisher，其他表需合并有依据的类别或精确/模拟检验。")
    elif p.kind == "nonparametric":
        if not p.group:
            raise AnalysisError("秩检验需要分组字段。")
        groups = list(data.groupby(p.group, observed=True, sort=True))
        if not 2 <= len(groups) <= 30 or any(len(g) < 3 for _, g in groups):
            raise AnalysisError("需要 2–30 组且每组至少 3 条有效记录。")
        arrays = [g[p.outcome].to_numpy(float) for _, g in groups]
        r.tables["分组描述"] = pd.DataFrame([{"组别": str(k), "n": len(g), "中位数": g[p.outcome].median(), "Q1": g[p.outcome].quantile(.25), "Q3": g[p.outcome].quantile(.75)} for k, g in groups])
        if data[p.outcome].nunique() < 2:
            raise AnalysisError("所有观测相同，无法进行秩检验。")
        if len(groups) == 2:
            test = stats.mannwhitneyu(*arrays, alternative="two-sided", method="auto")
            r.method = "Mann–Whitney U 独立组秩检验"
            r.metrics = {"U": float(test.statistic), "p": float(test.pvalue), "秩二列相关（第一组较大为正）": float(2*test.statistic/(len(arrays[0])*len(arrays[1]))-1)}
        else:
            test = stats.kruskal(*arrays)
            r.method = "Kruskal–Wallis"
            r.metrics = {"H": float(test.statistic), "p": float(test.pvalue), "ε²（截断为非负）": max(0., float((test.statistic-len(groups)+1)/(len(data)-len(groups))))}
            if p.options.get("pairwise", True):
                adjustment = p.options.get("adjustment", "holm")
                correction_label = {"holm": "Holm", "bonferroni": "Bonferroni", "fdr_bh": "BH"}[adjustment]
                r.method += f" + 两两 Mann–Whitney / {correction_label}"
                comparisons = [{"比较": f"{groups[i][0]} − {groups[j][0]}",
                                "p": float(stats.mannwhitneyu(arrays[i], arrays[j], alternative="two-sided").pvalue)}
                               for i, j in combinations(range(len(groups)), 2)]
                table = pd.DataFrame(comparisons)
                table[f"{correction_label}校正p"] = multipletests(table["p"], method=adjustment)[1]
                r.tables["两两秩比较"] = table
        r.warnings.append("秩检验比较分布位置/随机优势，只有分布形状相近时才能简化为中位数差异。效应量未估计区间。")
    elif paired:
        if p.subject in [p.outcome, p.group]:
            raise AnalysisError("样本 ID 不能同时作为条件或结果。")
        if data.duplicated([p.subject, p.group]).any():
            raise AnalysisError("每个样本每个条件应仅一条记录，技术重复需先明确汇总规则。")
        wide = data.pivot(index=p.subject, columns=p.group, values=p.outcome).dropna()
        k = wide.shape[1]
        if (p.kind == "wilcoxon" and k != 2) or (p.kind == "friedman" and k < 3) or len(wide) < 3:
            raise AnalysisError("Wilcoxon 需要两个条件，Friedman 需要至少三个条件，且至少三个完整样本。")
        arrays = [wide[c].to_numpy(float) for c in wide]
        if p.kind == "wilcoxon":
            if np.all(arrays[0] == arrays[1]):
                raise AnalysisError("所有配对差值为零，无法进行检验。")
            direction = p.options.get("alternative", "two-sided")
            zero_method = p.options.get("zero_method", "wilcox")
            test = stats.wilcoxon(*arrays, alternative=direction, zero_method=zero_method)
            r.notes.append(f"备择方向：{direction}，差值为 {wide.columns[0]} − {wide.columns[1]}，零差值规则：{zero_method}。")
            r.method = "Wilcoxon 配对符号秩检验"
            r.metrics = {"W": float(test.statistic), "p": float(test.pvalue), "完整配对数": len(wide)}
            r.warnings.append("Wilcoxon 位置解释依赖配对差值近似对称。")
        else:
            test = stats.friedmanchisquare(*arrays)
            r.method = "Friedman 重复测量秩检验"
            r.metrics = {"χ²": float(test.statistic), "p": float(test.pvalue), "Kendall W": float(test.statistic/(len(wide)*(k-1))), "完整样本数": len(wide)}
            r.warnings.append("Friedman p 值为渐近近似，小样本或条件数较少需谨慎。")
            if p.options.get("post_hoc"):
                from .suite import paired_comparisons
                r.tables["事后两两 Wilcoxon"] = paired_comparisons(
                    list(wide.columns), arrays, p, lambda a, b: stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.)
            else:
                r.notes.append("未执行事后两两检验。")
        r.n_used, r.n_dropped = len(wide)*k, len(df)-len(wide)*k
        r.tables["配对条件描述"] = pd.DataFrame([{"条件": str(c), "n": len(wide), "中位数": wide[c].median(), "均值": wide[c].mean()} for c in wide])
    elif p.kind == "normality":
        r.method = "分布描述与 Shapiro–Wilk 正态性检验"
        values = data[p.outcome].to_numpy(float)
        if np.ptp(values) == 0:
            raise AnalysisError("常数列无法检验正态性。")
        _normality(values, r, p.outcome)
        r.metrics = {"偏度": float(stats.skew(values, bias=False)), "超额峰度": float(stats.kurtosis(values, bias=False))}
        if p.options.get("dagostino"):
            if len(values) < 8:
                raise AnalysisError("D’Agostino–Pearson 检验至少需要 8 条有效观测。")
            statistic, p_value = stats.normaltest(values)
            r.metrics.update({"D’Agostino–Pearson K²": float(statistic), "D’Agostino–Pearson p": float(p_value)})
        r.warnings.append("正态性检验受样本量影响，不能仅凭 p 值决定分析方法；请结合分布图与研究设计。")
    elif p.kind == "one_sample":
        values = data[p.outcome].to_numpy(float)
        if np.std(values) == 0:
            raise AnalysisError("常数列无法进行 t 检验。")
        direction = p.options.get("alternative", "two-sided")
        test = stats.ttest_1samp(values, p.test_value, alternative=direction)
        ci = test.confidence_interval(1-p.alpha)
        r.method = "单样本双侧 t 检验" if direction == "two-sided" else "单样本单侧 t 检验"
        r.notes.append(f"备择方向：均值 {direction} 参考值。")
        r.metrics = {"参考值": p.test_value, "均值": float(values.mean()), "t": float(test.statistic), "p": float(test.pvalue), "自由度": len(values)-1, "均值CI下限": float(ci.low), "均值CI上限": float(ci.high), "Cohen d": float((values.mean()-p.test_value)/values.std(ddof=1))}
        _normality(values, r, p.outcome)
    elif p.kind in {"reliability", "pca", "factor_analysis"}:
        variables = p.variables
        if len(variables) < 2 or len(variables) != len(set(variables)) or any(c not in numeric_columns(data) for c in variables):
            raise AnalysisError("至少选择两个不重复的数值题项/变量。")
        x = data[variables].astype(float)
        if (x.std() == 0).any() or len(x) <= len(variables)+2:
            raise AnalysisError("题项含常数或有效样本不足（需大于变量数+2）。")
        if p.kind == "reliability":
            if not p.scale_confirmed:
                raise AnalysisError("请确认题项测量同一构念、计分方向一致，反向题已处理。")
            def alpha(frame):
                k = frame.shape[1]
                total_var = frame.sum(axis=1).var(ddof=1)
                if total_var <= 0:
                    raise AnalysisError("总分方差为零，无法估计 α。")
                return float(k/(k-1)*(1-frame.var(ddof=1).sum()/total_var))
            r.method = "Cronbach α 与校正题总相关"
            r.metrics = {"Cronbach α": alpha(x), "题项数": len(variables)}
            if p.options.get("standardized_alpha"):
                r.metrics["标准化 Cronbach α"] = alpha((x - x.mean()) / x.std(ddof=1))
            rows = []
            for c in variables:
                others = x.drop(columns=c)
                total = others.sum(axis=1)
                rows.append({"题项": c, "校正题总相关": float(stats.pearsonr(x[c], total).statistic) if total.std() else np.nan,
                             "删除该题α": alpha(others) if len(variables) > 2 else np.nan})
            r.tables["题项分析"] = pd.DataFrame(rows)
            r.warnings.append("α 不证明单维性或效度；未给出 α 的置信区间。不应只为提高 α 自动删题。")
        else:
            from sklearn.decomposition import PCA, FactorAnalysis
            standardized = (x-x.mean())/x.std(ddof=1)
            corr = standardized.corr().to_numpy()
            if np.linalg.matrix_rank(corr) < len(variables):
                raise AnalysisError("相关矩阵奇异，请检查重复题项或完全线性相关。")
            if p.kind == "pca" and p.n_components > min(x.shape):
                raise AnalysisError("主成分数不能超过变量数与样本数中的较小值。")
            if p.kind == "factor_analysis" and p.n_components >= min(x.shape):
                raise AnalysisError("因子数须小于变量数与样本数。")
            sign, logdet = np.linalg.slogdet(corr)
            if sign <= 0:
                raise AnalysisError("相关矩阵非正定，无法进行因子诊断。")
            inv = np.linalg.inv(corr)
            partial = -inv/np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
            np.fill_diagonal(partial, 0)
            off = corr.copy()
            np.fill_diagonal(off, 0)
            kmo = (off**2).sum()/((off**2).sum()+(partial**2).sum())
            chi = -(len(x)-1-(2*len(variables)+5)/6)*logdet
            r.diagnostics.update({"KMO": float(kmo), "Bartlett χ²": float(chi), "Bartlett p": float(stats.chi2.sf(chi, len(variables)*(len(variables)-1)/2))})
            if p.kind == "pca":
                whiten = p.options.get("whiten", False)
                model = PCA(n_components=p.n_components, random_state=p.seed, whiten=whiten).fit(standardized)
                if whiten:
                    scores = pd.DataFrame(model.transform(standardized), index=x.index,
                                          columns=[f"成分 {i + 1}" for i in range(p.n_components)])
                    r.tables["白化成分得分"] = scores.reset_index(names="原行索引")
                loadings = model.components_.T*np.sqrt(model.explained_variance_)
                r.method = "标准化主成分分析 PCA"
                r.tables["解释方差"] = pd.DataFrame({"成分": np.arange(1, p.n_components+1), "方差比例": model.explained_variance_ratio_, "累计比例": np.cumsum(model.explained_variance_ratio_)})
                r.metrics = {"累计解释方差": float(model.explained_variance_ratio_.sum())}
            else:
                rotation = p.options.get("rotation", "varimax")
                max_iter = p.options.get("max_iter", 2000)
                model = FactorAnalysis(n_components=p.n_components, rotation=rotation, random_state=p.seed, max_iter=max_iter).fit(standardized)
                loadings = model.components_.T
                r.method = f"探索性因子分析（最大似然 / {rotation.capitalize()} 正交旋转）" if rotation else "探索性因子分析（最大似然，不旋转）"
                r.tables["独特方差"] = pd.DataFrame({"变量": variables, "独特方差": model.noise_variance_})
                r.metrics = {"因子数": p.n_components, "迭代次数": model.n_iter_}
                if model.n_iter_ >= max_iter:
                    r.warnings.append("因子模型达到迭代上限，可能未收敛。")
            r.tables["载荷矩阵"] = pd.DataFrame(loadings, index=variables, columns=[f"维度{i+1}" for i in range(p.n_components)]).rename_axis("变量").reset_index()
            r.warnings.append("成分/因子数由你预设；KMO/Bartlett 不证明量表效度。PCA 与共同因子模型含义不同，不自动命名潜变量。")
    elif p.kind == "logistic":
        if not p.predictors or any(c not in numeric_columns(data) for c in p.predictors):
            raise AnalysisError("Logistic 至少需要一个数值自变量，类别变量放入协变量。")
        levels = sorted(data[p.outcome].astype(str).unique())
        if len(levels) != 2 or p.positive_class not in levels:
            raise AnalysisError("结果须恰有两个类别，并明确选择阳性/事件类别。")
        y = (data[p.outcome].astype(str) == p.positive_class).astype(float)
        design = pd.DataFrame({"截距": np.ones(len(data))}, index=data.index)
        roles = list(dict.fromkeys([*p.predictors, *p.covariates, *([p.batch] if p.batch else [])]))
        if p.subject and p.subject in [p.outcome, *roles]:
            raise AnalysisError("样本 ID 不能兼作分析变量。")
        for c in roles:
            if c == p.batch or c in p.categorical_covariates or c not in numeric_columns(data):
                if not 2 <= data[c].nunique() <= 30:
                    raise AnalysisError("类别协变量需 2–30 个水平。")
                design = pd.concat([design, pd.get_dummies(data[c].astype(str), prefix=c, drop_first=True, dtype=float)], axis=1)
            else:
                design[c] = data[c].astype(float)
        if design.columns.duplicated().any() or np.linalg.matrix_rank(design) < design.shape[1]:
            raise AnalysisError("模型存在共线性或变量名冲突。")
        if min(y.sum(), len(y)-y.sum()) < max(5, design.shape[1]):
            raise AnalysisError("事件/非事件数量过少，不足以拟合当前模型。")
        model = sm.Logit(y, design).fit(disp=False, maxiter=p.options.get("max_iter", 200))
        if not model.mle_retvals["converged"] or not np.isfinite(model.bse).all() or abs(model.params).max() > 30:
            raise AnalysisError("模型未收敛或可能完全分离，请减少变量或更换方法。")
        ci = model.conf_int(alpha=p.alpha)
        r.method = "二元 Logistic 回归（最大似然）"
        r.metrics = {"事件数": int(y.sum()), "McFadden伪R²": float(model.prsquared), "p": float(model.llr_pvalue), "AIC": float(model.aic)}
        r.tables["Logistic系数"] = pd.DataFrame({"变量": design.columns, "log odds系数": model.params.to_numpy(), "OR": np.exp(model.params.to_numpy()), "OR_CI下限": np.exp(ci.iloc[:, 0].to_numpy()), "OR_CI上限": np.exp(ci.iloc[:, 1].to_numpy()), "p": model.pvalues.to_numpy()})
        r.notes.append(f"事件类别：{p.positive_class}；参考类别：{next(x for x in levels if x != p.positive_class)}。总体 p 为似然比检验。")
        r.warnings.append("OR 不等于风险比；连续变量假定 log odds 线性。尚未进行外部验证和预测校准。")
    if "p" in r.metrics and not np.isfinite(r.metrics["p"]):
        raise AnalysisError("检验退化，未能得到有限 p 值。")
    if inferential:
        r.notes.append("检验为双侧/总体检验。跨指标与多次探索需另行控制多重性；正式假设确认后再推断。")
    return r
