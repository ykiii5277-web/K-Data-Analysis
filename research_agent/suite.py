"""Numerical backends for the eight-category method catalog."""
from itertools import combinations
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from .analysis_types import PAIRED_COLUMNS, ordered_values
from .analysis_options import tree_parameters
from .catalog import METHODS, method_path
from .special_catalog import SPECIAL
from .data import numeric_columns

LEGACY = {"frequency","descriptive","crosstab","correlation","regression","nonparametric","one_sample","normality","reliability","factor_analysis","pca","logistic","wilcoxon","friedman"}
SUITE = set(METHODS)-LEGACY-SPECIAL.keys()


def need(condition, message):
    from .analysis import AnalysisError
    if not condition:
        raise AnalysisError(message)


def prepare(df, p, columns, infer=False, repeats=False):
    columns = list(dict.fromkeys(c for c in columns if c))
    need(all(c in df for c in columns), "所选字段不存在。")
    need(len(columns)>0, "请选择分析变量。")
    if infer:
        need(p.design != "unknown", "请先明确研究设计。")
        need(p.kind in PAIRED_COLUMNS or p.design == ("paired" if repeats else "independent"), "该方法与当前研究设计不一致。")
        if p.subject and not repeats:
            need(p.subject in df and df[p.subject].notna().all() and not df[p.subject].duplicated().any(), "独立样本推断/随机测试划分要求受试者 ID 唯一且非空。")
    need(not df.duplicated().any() or p.duplicates_acknowledged, "存在完全重复行，请先核实并明确是否保留。")
    d = df[columns].replace([np.inf,-np.inf],np.nan).dropna().copy()
    need(p.options.get('missing_rows') != 'require' or len(df) == len(d), '所选字段有缺失或非有限值，已按设置停止计算。')
    need(len(d)>=3, "所需字段的完整案例少于 3 条。")
    return d


def paired_comparisons(labels, arrays, plan, p_value):
    need(len(labels) <= 30, "事后两两比较最多支持 30 个条件。")
    comparisons = pd.DataFrame([{"比较": f"{labels[i]} − {labels[j]}", "p": p_value(arrays[i], arrays[j])}
                                for i, j in combinations(range(len(labels)), 2)])
    adjustment = plan.options.get("adjustment", "holm")
    comparisons["校正p"] = multipletests(comparisons["p"], method=adjustment)[1]
    comparisons["校正方法"] = adjustment
    return comparisons


def index_interval(values, plan, result, statistic):
    reps = plan.options.get("interval_reps", 0)
    if not reps:
        return
    need(plan.design == "independent", "重抽样区间需要确认独立样本。")
    need(20 <= len(values) <= 10000, "重抽样区间要求 20–10,000 条有效记录。")
    rng = np.random.default_rng(plan.seed)
    samples = [statistic(rng.choice(values, len(values), replace=True)) for _ in range(reps)]
    valid = [sample for sample in samples if np.isfinite(sample)]
    need(len(valid) >= .9 * reps, "有效重抽样不足，无法估计区间。")
    lower, upper = np.quantile(valid, [plan.alpha / 2, 1 - plan.alpha / 2])
    result.metrics.update({"bootstrap 下限": float(lower), "bootstrap 上限": float(upper)})
    result.notes.append(f"基于 {len(valid):,} 次有效重抽样的 {(1-plan.alpha)*100:g}% 百分位区间。")


def numeric(d, columns):
    need(all(c in numeric_columns(d) for c in columns), "本方法所选指标/自变量必须是数值字段；请先明确编码与单位。")
    a=d[columns].to_numpy(float)
    need(np.isfinite(a).all(), "数值中存在非有限值。")
    return a


def visualization_sample(data, plan):
    """Validate the same complete records and display limit used by the renderer."""
    displayed = data.head(plan.options.get("plot_rows", 5000))
    kind = plan.kind
    if kind == "viz_bubble":
        need(len(plan.variables) == 1, "气泡图需要一个大小字段。")
        sizes = numeric(displayed, plan.variables).ravel()
        need((sizes >= 0).all() and (sizes > 0).any(), "气泡大小需非负且至少有一个正值。")
    elif kind == "viz_roc":
        labels = displayed[plan.outcome].astype(str)
        need(labels.nunique() == 2 and plan.positive_class in set(labels),
             "绘图范围内必须有两个真实结果类别，并指定其中一个为事件类别。")
    elif kind in {"viz_kde", "viz_qq"}:
        need(displayed[plan.outcome].nunique() > 1, "绘图范围内的数值须有变异。")
    elif kind in {"viz_pie", "viz_pareto"}:
        need(displayed[plan.outcome].nunique() <= 30, "类别图最多 30 类，请先明确合并规则。")
    elif kind in {"viz_box", "viz_violin", "viz_error"}:
        groups = [group[plan.outcome] for _, group in displayed.groupby(plan.group, observed=True)] if plan.group else [displayed[plan.outcome]]
        need(len(groups) <= 30, "分组最多 30 类。")
        if kind == "viz_violin":
            need(all(len(group) >= 3 and group.nunique() > 1 for group in groups), "小提琴图各组至少需要 3 条记录，且数值须有变异。")
        elif kind == "viz_error":
            need(all(len(group) >= 2 for group in groups), "误差线图各组至少需要 2 条记录。")
    return displayed


def coefficients(r, fit, names=None, exponent=False):
    b=np.asarray(fit.params).reshape(-1); ci=np.asarray(fit.conf_int(alpha=r.diagnostics.get("alpha",.05)))
    need(ci.shape==(len(b),2), "该模型的系数输出维度不受支持。")
    need(np.isfinite(b).all() and np.isfinite(ci).all(),"模型系数或区间不可估计，检查样本、共线性、分离或离散参数边界。")
    frame=pd.DataFrame({"变量": list(names or fit.model.exog_names), "系数":b, "标准误":np.asarray(fit.bse).reshape(-1), "p":np.asarray(fit.pvalues).reshape(-1), "CI下限":ci[:,0], "CI上限":ci[:,1]})
    if exponent:
        frame["exp(系数)"]=np.exp(b)
        frame["exp(CI下限)"]=np.exp(ci[:,0]); frame["exp(CI上限)"]=np.exp(ci[:,1])
    r.tables["系数与区间"]=frame
    try:
        r.metrics["AIC"]=float(fit.aic)
    except (AttributeError,NotImplementedError):
        pass
    if hasattr(fit,"rsquared"): r.metrics["R²"]=float(fit.rsquared)


def run_suite(df,p):
    from .analysis import AnalysisResult, _summary, run_analysis
    k=p.kind
    if k in {"anova","independent_t","paired_t","medical_chi","fisher","odds_ratio","ols","efa","retest"}:
        alias={"anova":"group_comparison","independent_t":"group_comparison","paired_t":"group_comparison","medical_chi":"crosstab","fisher":"crosstab","odds_ratio":"crosstab","ols":"regression","efa":"factor_analysis","retest":"correlation"}[k]
        if k in {"independent_t","paired_t"}:
            need(p.group and df[p.group].nunique()==2,"t 检验需要恰好两个组/条件。")
            need(p.design==("paired" if k=="paired_t" else "independent"),"请确认相应的独立/配对设计。")
        if k == "anova":
            need(p.design == "independent", "方差比较需要确认独立样本设计。")
        if k in {"fisher","odds_ratio"}: need(p.group and df[p.group].nunique()==2 and df[p.outcome].nunique()==2,"Fisher / OR 要求 2×2 表；请核实类别含义。")
        r=run_analysis(df,p.model_copy(update={"kind":alias}))
        if k == "fisher":
            need("Fisher双侧p" in r.metrics, "有效样本中需要恰好两个行类别和两个列类别。")
            counts = pd.crosstab(r.plot_data[p.group], r.plot_data[p.outcome])
            direction = p.options.get("alternative", "two-sided")
            odds, probability = stats.fisher_exact(counts.to_numpy(), alternative=direction)
            r.metrics = {"p": float(probability), "样本比值比": float(odds)}
            r.notes.append(f"备择方向：{direction}；比值比方向按交叉表行列排序。")
            r.warnings = [warning for warning in r.warnings if not warning.startswith("期望频数偏小")]
            r.method = "Fisher 双侧精确检验" if direction == "two-sided" else "Fisher 单侧精确检验"
            return r
        if k=="odds_ratio":
            from statsmodels.stats.contingency_tables import Table2x2
            t=pd.crosstab(r.plot_data[p.group],r.plot_data[p.outcome])
            need((t.to_numpy()>0).all(),"OR 区间的四格频数需均大于零；本方法不自动加伪计数。")
            if p.options.get("or_interval") == "conditional":
                from scipy.stats.contingency import odds_ratio
                test = odds_ratio(t.to_numpy(), kind="conditional")
                lo, hi = test.confidence_interval(1 - p.alpha)
                odds = test.statistic
            else:
                test = Table2x2(t.to_numpy(), shift_zeros=False)
                lo, hi = test.oddsratio_confint(alpha=p.alpha)
                odds = test.oddsratio
            r.metrics.update({"OR":odds,"OR CI下限":lo,"OR CI上限":hi})
            r.notes.append("OR 方向依照交叉表的行列排序；参考类别需在解释时核实。")
        r.method=METHODS[k].label+" · "+r.method
        return r
    roles=METHODS[k].roles
    variable_only={"item_analysis","harman","rwg","icc","multiple_response","cochran_q","apriori","kmeans","hierarchical","dbscan"}
    cols=[] if k in variable_only or METHODS[k].category=="综合评价" or (k=="descriptive" and p.variables) or k in {"kaplan_meier","cox"} else [p.outcome]
    if "variables" in roles: cols+=p.variables
    if "group" in roles: cols+=[p.group]
    if "predictors" in roles: cols+=p.predictors
    if "covariates" in roles: cols+=p.covariates
    if "batch" in roles: cols+=[p.batch]
    if "instruments" in roles: cols+=p.instruments
    if "time" in roles: cols+=[p.time]
    if "event" in roles: cols+=[p.event]
    repeat=k in {"repeated_anova"}
    infer=k in {"levene","two_sample_ks","permutation","sign_test","one_wilcoxon","tukey","partial_corr","mediation","moderation","quantile","multinomial","ordinal","two_way_anova","three_way_anova","ancova","probit","poisson","negative_binomial","kappa","mcnemar","cochran_q","cox","kaplan_meier","robust","heteroscedasticity","iv2sls","repeated_anova","viz_error","viz_forest"} or k.startswith("ml_")
    if repeat: cols+=[p.subject]
    if p.validate_prediction:
        need(not df.duplicated().any(), "随机验证可能把完全重复记录分到训练集与测试集，请先核实重复记录。")
    d=prepare(df,p,cols,infer,repeat)
    r=AnalysisResult(METHODS[k].label,len(df),len(d),len(df)-len(d),plot_data=d.copy())
    r.diagnostics["alpha"]=p.alpha
    r.notes=["采用所需字段完整案例，不自动插补或删异常值；所有数值由本机统计程序计算。",METHODS[k].help]
    if r.n_dropped: r.warnings.append(f"所需字段排除缺失/非有限值 {r.n_dropped} 行。")
    if k.startswith("viz_"):
        limit = p.options.get("plot_rows", 5000)
        r.tables["绘图数据"] = visualization_sample(d, p).copy()
        r.notes.append(f"图形最多展示前 {limit:,} 条有效记录。")
        return r
    if k.startswith("ml_"): return machine_learning(d,p,r)
    if METHODS[k].category=="综合评价": return evaluation(d,p,r)
    if k in {"adf","arima","acf_pacf","kpss","ljung_box","seasonal","sarima","granger","cointegration"}: return time_series(d,p,r)
    if k in {"kmeans","hierarchical","dbscan","mds"}: return clustering(d,p,r)
    if k in {"ridge","lasso","pls","curve","quantile","robust","heteroscedasticity","iv2sls","multinomial","ordinal","probit","poisson","negative_binomial","mediation","moderation","partial_corr","two_way_anova","three_way_anova","ancova"}: return regression(d,p,r)
    if k in {"kaplan_meier","cox"}: return survival(d,p,r)
    y=d[p.outcome] if p.outcome in d else None
    if k=="descriptive":
        fields=p.variables or [p.outcome]; numeric(d,fields)
        groups = list(d.groupby(p.group, observed=True)) if p.group else [("全部", d)]
        need(len(groups) <= 30, "描述统计分组最多 30 个水平。")
        summary = pd.DataFrame([{"变量": name, "分组": str(group), **_summary(sample[name], p.alpha, quartiles=p.options.get("quartiles", True))}
                                for group, sample in groups for name in fields])
        if p.design != "independent":
            summary = summary.drop(columns=["均值CI下限", "均值CI上限"])
            r.warnings.append("尚未确认独立观测，描述表汇总记录的分布。")
        r.tables["描述统计"] = summary
        return r
    if k=="classified_summary":
        need(p.group,"分类汇总需要分组字段。")
        fields=p.variables or [p.outcome]; numeric(d,fields)
        summaries = ["count", "mean", "std", "median", "min", "max"]
        if p.options.get("quartiles"):
            def q25(series):
                return series.quantile(.25)

            def q75(series):
                return series.quantile(.75)

            summaries += [q25, q75]
        r.tables["分类汇总"] = d.groupby(p.group, observed=True)[fields].agg(summaries).reset_index()
        r.tables["分类汇总"].columns=["_".join(str(x) for x in c if x) if isinstance(c,tuple) else c for c in r.tables["分类汇总"].columns]
    elif k in {"levene","two_sample_ks","permutation","tukey"}:
        need(p.group,"请选择分组字段。")
        numeric(d,[p.outcome]); groups=list(d.groupby(p.group,observed=True)); arrays=[g[p.outcome].to_numpy() for _,g in groups]
        need(2<=len(groups)<=30 and min(map(len,arrays))>=3,"需 2–30 组且每组至少 3 条记录。")
        if k=="levene": test=stats.levene(*arrays, center=p.options.get("center", "median"))
        elif k=="two_sample_ks":
            need(len(arrays)==2,"两样本 KS 需要两个组。")
            test=stats.ks_2samp(*arrays, alternative=p.options.get("alternative", "two-sided"), method=p.options.get("ks_method", "auto"))
        elif k=="permutation":
            need(len(arrays)==2,"两样本置换检验需要两个组。")
            test=stats.permutation_test(arrays,lambda a,b:np.mean(a)-np.mean(b),vectorized=False,n_resamples=p.bootstrap_reps,random_state=p.seed,alternative=p.options.get("alternative", "two-sided"))
        else:
            from statsmodels.stats.multicomp import pairwise_tukeyhsd
            mode = p.options.get("variance_mode", "equal")
            r.method = "Tukey HSD" if mode == "equal" else "Games–Howell"
            if mode == "equal":
                fit = pairwise_tukeyhsd(y, d[p.group].astype(str), alpha=p.alpha)
                r.tables[r.method] = pd.DataFrame(fit._results_table.data[1:], columns=fit._results_table.data[0])
            else:
                variances = [a.var(ddof=1)/len(a) for a in arrays]
                comparisons = []
                for i, j in combinations(range(len(groups)), 2):
                    left, right = variances[i], variances[j]
                    need(left + right > 0, "两个组的方差同时为零，无法计算 Games–Howell。")
                    error = np.sqrt((left + right) / 2)
                    dof = (left + right)**2 / (left**2/(len(arrays[i])-1) + right**2/(len(arrays[j])-1))
                    difference = arrays[j].mean() - arrays[i].mean()
                    margin = stats.studentized_range.ppf(1 - p.alpha, len(groups), dof) * error
                    probability = stats.studentized_range.sf(abs(difference) / error, len(groups), dof)
                    comparisons.append({"组 1": str(groups[i][0]), "组 2": str(groups[j][0]), "组 2 − 组 1": difference,
                                        "下限": difference-margin, "上限": difference+margin, "校正 p": probability})
                r.tables[r.method] = pd.DataFrame(comparisons)
            return r
        r.metrics={"统计量":float(test.statistic),"p":float(test.pvalue)}
    elif k in {"sign_test","one_wilcoxon"}:
        numeric(d,[p.outcome]); diff=y-p.test_value; nonzero=diff[diff!=0]
        need(len(nonzero)>0,"所有观测均等于参考值。")
        alternative = p.options.get("alternative", "two-sided")
        if k == "sign_test":
            test = stats.binomtest(int((nonzero > 0).sum()), len(nonzero), .5, alternative=alternative)
        else:
            test = stats.wilcoxon(diff, alternative=alternative, zero_method=p.options.get("zero_method", "wilcox"))
        r.notes.append(f"备择方向：{alternative}。")
        r.metrics={"统计量":float(test.statistic),"p":float(test.pvalue),"参考值":p.test_value,"非零差数":len(nonzero)}
    elif k in {"item_analysis","harman","rwg","icc","multiple_response","cochran_q"}:
        need(len(p.variables)>=2,"至少选择两个题项/评定列。")
        a=numeric(d,p.variables); n,m=a.shape
        if k=="multiple_response":
            need(np.isin(a,[0,1]).all(),"多选题需先拆成 0/1 列。")
            responses_only = p.options.get("respondents_only", False)
            denominator = int(np.any(a != 0, axis=1).sum()) if responses_only else n
            need(denominator > 0, "未找到至少选中一项的有效作答者。")
            counts = a.sum(0)
            options = [name.split("__", 1)[-1] for name in p.variables] if all(
                name.startswith(p.outcome + "__") for name in p.variables) else p.variables
            r.tables["多选响应"] = pd.DataFrame({"选项":options,"选择次数":counts,"个案百分比":counts/denominator*100,"响应百分比":counts/max(counts.sum(),1)*100})
            r.metrics["个案分母"] = denominator
        elif k=="cochran_q":
            from statsmodels.stats.contingency_tables import cochrans_q
            need(m>=3,"Cochran Q 需要至少三个条件列，两个条件请使用配对卡方。")
            need(np.isin(a,[0,1]).all(),"Cochran Q 需要 0/1 配对字段。")
            fit=cochrans_q(a); r.metrics={"Q":fit.statistic,"p":fit.pvalue}
            if p.options.get("post_hoc"):
                def exact_p(first, second):
                    gained = int(((first == 0) & (second == 1)).sum())
                    lost = int(((first == 1) & (second == 0)).sum())
                    return stats.binomtest(gained, gained + lost, .5).pvalue if gained + lost else 1.

                r.tables["事后两两 McNemar"] = paired_comparisons(p.variables, a.T, p, exact_p)
        elif k=="item_analysis":
            need(p.scale_confirmed,"请确认同一构念及计分方向。")
            rows=[]
            correlation = stats.spearmanr if p.options.get("item_correlation") == "spearman" else stats.pearsonr
            for i,c in enumerate(p.variables):
                total=np.delete(a,i,axis=1).sum(1)
                rows.append({"题项":c,"均值":a[:,i].mean(),"标准差":a[:,i].std(ddof=1),"校正题总相关":correlation(a[:,i],total).statistic if np.std(total)>0 and np.std(a[:,i])>0 else np.nan})
            r.tables["项目分析"]=pd.DataFrame(rows)
        elif k=="harman":
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            need(np.all(a.std(0)>0),"题项不能是常数。")
            fit=PCA().fit(StandardScaler().fit_transform(a) if p.options.get("scale_items", True) else a); r.metrics={"首成分解释方差比例":float(fit.explained_variance_ratio_[0])}
            r.warnings.append("未旋转首成分只是筛查，不能据此认定存在或排除共同方法偏差。")
        elif k=="rwg":
            need(p.scale_confirmed and p.test_value>=2 and float(p.test_value).is_integer(),"rwg 需确认量表，并以参考值填写量尺类别数（如 5）。")
            need(np.all((a>=1)&(a<=p.test_value)&(a==np.floor(a))),"rwg 量尺需为 1 到所填类别数的整数。")
            expected = p.options.get("null_variance") or (p.test_value**2-1)/12
            r.tables["rwg"]=pd.DataFrame({"题项":p.variables,"rwg":1-a.var(0,ddof=1)/expected})
            r.notes.append(f"零分布方差为 {expected:g}；负值如实保留。")
        else:
            grand=a.mean(); msr=m*np.sum((a.mean(1)-grand)**2)/(n-1); msc=n*np.sum((a.mean(0)-grand)**2)/(m-1)
            mse=np.sum((a-a.mean(1)[:,None]-a.mean(0)[None,:]+grand)**2)/((n-1)*(m-1))
            den=msr+(m-1)*mse+m*(msc-mse)/n
            kind = p.options.get("icc_type", "ICC(2,1)")
            if kind == "ICC(3,1)":
                den = msr + (m - 1) * mse
            need(den > 0, "ICC 分母无效。")
            r.metrics={kind:float((msr-mse)/den),"受试者数":n,"评定者数":m}
            r.warnings.append("当前提供 ICC 点估计，未提供置信区间；负估计如实保留。")
    elif k=="nps":
        a=numeric(d,[p.outcome]).ravel(); need(np.isin(a,np.arange(11)).all(),"NPS 评分须为 0–10 整数。")
        scores = np.select([a >= 9, a <= 6], [100., -100.])
        r.metrics={"NPS":float(scores.mean()),"推荐者比例":float((a>=9).mean()),"贬损者比例":float((a<=6).mean())}
        index_interval(scores, p, r, np.mean)
    elif k=="correspondence":
        need(p.group,"对应分析需两个类别字段。")
        table=pd.crosstab(d[p.group],y); need(min(table.shape)>=2 and max(table.shape)<=50,"列联表需至少 2×2，最多 50 个水平。")
        a=table.to_numpy()/table.to_numpy().sum(); rs=a.sum(1); cs=a.sum(0)
        u,s,v=np.linalg.svd((a-rs[:,None]*cs[None,:])/np.sqrt(rs[:,None]*cs[None,:]),full_matrices=False)
        dimensions = min(p.options.get("dimensions", 2), min(table.shape) - 1)
        r.tables["行坐标"]=pd.DataFrame(u[:,:dimensions]*s[:dimensions]/np.sqrt(rs[:,None]),index=table.index).reset_index()
        r.tables["列坐标"]=pd.DataFrame(v.T[:,:dimensions]*s[:dimensions]/np.sqrt(cs[:,None]),index=table.columns).reset_index()
        r.tables["惯量"]=pd.DataFrame({"维度":np.arange(1,len(s)+1),"惯量":s*s})
    elif k in {"kappa","mcnemar"}:
        need(p.group,"请选择第二个配对分类字段。")
        from statsmodels.stats.inter_rater import cohens_kappa
        from statsmodels.stats.contingency_tables import mcnemar
        levels=sorted(set(y.astype(str))|set(d[p.group].astype(str)))
        t=pd.crosstab(y.astype(str),d[p.group].astype(str)).reindex(index=levels,columns=levels,fill_value=0)
        need(len(levels)<=30,"类别数过多。")
        if k=="kappa":
            need(len(levels)>=2,"Kappa 至少需要两个类别。")
            fit=cohens_kappa(t.to_numpy()); margin=stats.norm.ppf(1-p.alpha/2)*np.sqrt(fit.var_kappa)
            need(np.isfinite(fit.kappa) and np.isfinite(margin),"当前配对分类无法估计 Kappa 或区间，检查恒定评定和类别编码。")
            r.metrics={"Kappa":float(fit.kappa),"CI下限":float(fit.kappa-margin),"CI上限":float(fit.kappa+margin)}
            if p.options.get("agreement_details"):
                counts = t.to_numpy()
                total = counts.sum()
                r.metrics["观察一致率"] = float(np.trace(counts) / total)
                r.metrics["预期一致率"] = float((counts.sum(0)/total) @ (counts.sum(1)/total))
        else:
            need(t.shape==(2,2),"配对卡方需要两个类别。")
            mode = p.options.get("mcnemar_p", "exact")
            fit = mcnemar(t.to_numpy(), exact=mode=="exact", correction=mode=="corrected")
            r.metrics = {"统计量": float(fit.statistic), "精确p" if mode == "exact" else "渐近p": float(fit.pvalue)}
        r.tables["配对交叉表"]=t.reset_index()
    elif k=="bland_altman":
        need(len(p.predictors)==1,"请选择一个配对测量字段。")
        a=numeric(d,[p.outcome,p.predictors[0]]); diff=a[:,0]-a[:,1]; mean=diff.mean(); sd=diff.std(ddof=1)
        level = p.options.get("loa_level")
        factor = 1.96 if level is None else stats.norm.ppf((1 + level) / 2)
        r.metrics={"均值差":mean,"一致性下限":mean-factor*sd,"一致性上限":mean+factor*sd}
        r.tables["一致性绘图数据"]=pd.DataFrame({"两测量均值":a.mean(1),"配对差":diff})
        r.warnings.append("一致性界限不是置信区间，是否可接受需预先定义临床/测量容许差。")
    elif k=="repeated_anova":
        from statsmodels.stats.anova import AnovaRM
        need(p.subject and p.group,"重复测量需要受试者 ID 和条件字段。")
        numeric(d,[p.outcome]); need(not d.duplicated([p.subject,p.group]).any(),"每人每条件只能一行。")
        wide=d.pivot(index=p.subject,columns=p.group,values=p.outcome).dropna(); need(len(wide)>=3 and wide.shape[1]>=2,"完整重复测量样本不足。")
        clean=d[d[p.subject].isin(wide.index)]
        fit=AnovaRM(clean,depvar=p.outcome,subject=p.subject,within=[p.group]).fit()
        r.tables["重复测量 ANOVA"]=fit.anova_table.reset_index(); r.n_used=len(clean); r.n_dropped=len(df)-len(clean)
        if p.options.get("sphericity") and wide.shape[1] >= 3:
            values = wide.to_numpy(float)
            centered = values - values.mean(axis=1, keepdims=True)
            covariance = np.cov(centered, rowvar=False)
            trace = np.trace(covariance)
            square_trace = np.sum(covariance**2)
            need(square_trace > 0, "无组内变异，无法校正球形性。")
            epsilon = float(np.clip(trace**2 / ((wide.shape[1] - 1) * square_trace), 1/(wide.shape[1] - 1), 1))
            row = fit.anova_table.iloc[0]
            num, den_df = epsilon * row["Num DF"], epsilon * row["Den DF"]
            r.tables["Greenhouse–Geisser"] = pd.DataFrame([{"ε": epsilon, "分子自由度": num, "分母自由度": den_df,
                "F": row["F Value"], "校正 p": stats.f.sf(row["F Value"], num, den_df)}])
        elif wide.shape[1] >= 3:
            r.warnings.append("未做球形性校正；必要时补充诊断、Friedman 检验或混合模型。")
    elif k=="runs":
        from statsmodels.sandbox.stats.runs import runstest_1samp
        numeric(d,[p.outcome]); z,pv=runstest_1samp(y,cutoff=p.options.get("cutoff", "median")); r.metrics={"z":float(z),"p":float(pv)}
    elif k in {"gini","theil"}:
        a=numeric(d,[p.outcome]).ravel(); need(np.min(a)>=0 and a.mean()>0,"不平等指标要求非负且均值大于零。")
        def statistic(values):
            mean = values.mean()
            if not mean:
                return np.nan
            if k == "gini":
                ordered = np.sort(values)
                size = len(ordered)
                return (2 * np.sum(np.arange(1, size + 1) * ordered) / (size * ordered.sum())) - (size + 1) / size
            positive = values[values > 0] / mean
            return np.sum(positive * np.log(positive)) / len(values)

        r.metrics = {METHODS[k].label: float(statistic(a))}
        index_interval(a, p, r, statistic)
    elif k=="apriori":
        fields=p.variables; need(2<=len(fields)<=20 and len(d)<=50000,"关联规则需要 2–20 个条目、最多 50,000 行。")
        a=numeric(d,fields); need(np.isin(a,[0,1]).all(),"事务条目须为 0/1。")
        supports={}
        for size in range(1, min(len(fields), p.options.get("max_itemset", 3)) + 1):
            for indexes in combinations(range(len(fields)),size):
                sup=float(np.all(a[:,indexes]==1,axis=1).mean())
                if sup>=p.min_support: supports[frozenset(indexes)]=sup
        rows=[]
        for item,sup in supports.items():
            if len(item)<2: continue
            for j in item:
                left=item-{j}; conf=sup/supports[left]; lift=conf/supports[frozenset({j})]
                if conf < p.options.get("min_confidence", 0.): continue
                rows.append({"前件":" & ".join(fields[i] for i in sorted(left)),"后件":fields[j],"支持度":sup,"置信度":conf,"提升度":lift})
        r.tables["关联规则"]=pd.DataFrame(rows,columns=["前件","后件","支持度","置信度","提升度"])
    else:
        need(False,f"方法尚未绑定计算器：{k}")
    return r


def ordinal_design(data, plan):
    terms = {}
    references = {}
    matrix = pd.DataFrame(index=data.index)
    for name in (*plan.predictors, *plan.covariates):
        if name in plan.categorical_covariates:
            values = data[name]
            order = ordered_values(values)
            if order is not None:
                labels = pd.DataFrame({"label": values.astype(str).to_numpy(), "order": order.to_numpy()})
                levels = labels.drop_duplicates().sort_values("order")["label"].tolist()
            else:
                levels = sorted(values.astype(str).unique())
            need(len(levels) >= 2, f"「{name}」在完整样本中只有一个类别。")
            references[name] = levels[0]
            terms[name] = []
            for level in levels[1:]:
                key = f"x{matrix.shape[1]}"
                matrix[key] = data[name].astype(str).eq(level).astype(float)
                terms[name].append((key, f"{name}｜{level} 对比 {levels[0]}"))
        else:
            key = f"x{matrix.shape[1]}"
            matrix[key] = numeric(data, [name]).ravel()
            terms[name] = [(key, name)]
    need(matrix.shape[1] > 0, "请选择至少一个解释变量。")
    full = sm.add_constant(matrix, has_constant="add")
    need(len(full) > full.shape[1] + 2 and np.linalg.matrix_rank(full.to_numpy()) == full.shape[1],
         "有序模型的解释变量完全共线、恒定或样本不足。")
    return matrix, terms, references


def ordinal_regression(data, plan, result):
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    outcome = data[plan.outcome].astype(str)
    levels = [level for level in plan.category_order if level in set(outcome)]
    need(2 <= len(levels) <= 10 and set(levels) == set(outcome) and len(set(levels)) == len(levels),
         "请提供完整、不重复的从低到高类别顺序，当前有效样本最多支持 10 类。")
    codes = pd.Categorical(outcome, categories=levels, ordered=True).codes
    matrix, terms, references = ordinal_design(data, plan)
    link = plan.options.get("ordinal_link", "logit")
    maxiter = plan.options.get("max_iter", 500)

    def fit(exog):
        return OrderedModel(codes, exog, distr=link).fit(method="bfgs", disp=False, maxiter=maxiter)

    def valid(model):
        return model.mle_retvals.get("converged", False) and np.isfinite(model.params).all()

    adjusted = fit(matrix)
    need(valid(adjusted), "有序模型未收敛，请检查稀疏类别和完全分离。")
    confidence = adjusted.conf_int(alpha=plan.alpha)
    exponentiate = link == "logit"
    parameter_label = "较高类别 OR" if exponentiate else "潜在尺度系数"

    def effects(model, intervals, name_terms):
        rows = []
        for key, label in name_terms:
            values = [model.params[key], *intervals.loc[key]]
            if exponentiate:
                with np.errstate(over="ignore"):
                    values = np.exp(values)
            rows.append({"变量与对照": label, parameter_label: values[0], "区间下限": values[1],
                         "区间上限": values[2], "p": model.pvalues[key]})
        return rows

    all_terms = [term for term_list in terms.values() for term in term_list]
    rows = effects(adjusted, confidence, all_terms)
    primary = terms.get(plan.primary_term, [])
    if primary and exponentiate:
        design = sm.add_constant(matrix, has_constant="add")
        thresholds = []
        complete = True
        for index, level in enumerate(levels[:-1]):
            cutoff = codes > index
            with warnings.catch_warnings(record=True) as alerts:
                warnings.simplefilter("always")
                try:
                    binary = sm.GLM(cutoff.astype(int), design, family=sm.families.Binomial()).fit(maxiter=maxiter)
                except (ValueError, np.linalg.LinAlgError, RuntimeError):
                    binary = None
            estimable = (binary is not None and binary.converged and np.isfinite(binary.params).all()
                         and not any("separation" in str(alert.message).lower() for alert in alerts))
            complete &= estimable
            counts = {"分界（高于）": level, "较高类别记录": int(cutoff.sum()), "其余记录": int((~cutoff).sum())}
            if estimable:
                for row in effects(binary, binary.conf_int(alpha=plan.alpha), primary):
                    row.pop("p")
                    thresholds.append({**counts, **row})
            else:
                thresholds.append({**counts, "变量与对照": "此分界未能稳定估计"})
        threshold_table = pd.DataFrame(thresholds)
        result.tables["各分界独立拟合（诊断）"] = threshold_table
        questionable = set()
        for _, label in primary:
            selected = threshold_table.loc[threshold_table["变量与对照"].eq(label)]
            lower, upper = selected.get("区间下限"), selected.get("区间上限")
            if (not complete or lower is None or not np.isfinite(lower).all() or not np.isfinite(upper).all()
                    or lower.max() > upper.min()):
                questionable.add(label)
        if questionable:
            result.warnings.append("部分主要对照的分界估计不稳定或区间不重叠。共同 OR、置信区间和 p 值已撤下，请参照分界诊断及样本量。")
            for row in rows:
                if row["变量与对照"] in questionable:
                    row.update({key: np.nan for key in (parameter_label, "区间下限", "区间上限", "p")})
        primary_labels = {label for _, label in primary}
        primary_rows = [row for row in rows if row["变量与对照"] in primary_labels]
        probabilities = np.array([row["p"] for row in primary_rows], dtype=float)
        if len(probabilities) > 1:
            corrected = multipletests(np.nan_to_num(probabilities, nan=1.), method="holm")[1]
            for row, adjusted_p in zip(primary_rows, corrected):
                row["主要对照 Holm 校正p"] = adjusted_p if np.isfinite(row["p"]) else np.nan
            result.notes.append("同一主要分类解释项的全部参考组对照纳入 Holm 校正，包括不可报告的对照。区间为逐项区间。")
        result.notes.append("逐分界拟合独立二元 Logit，核对收敛与区间重叠。此检查用于发现明显的比例优势冲突，仍需结合正式联合检验判断。")
        if len(primary) < matrix.shape[1]:
            baseline = fit(matrix[[key for key, _ in primary]])
            if valid(baseline):
                comparison = [{"调整": "未调整", **row}
                              for row in effects(baseline, baseline.conf_int(alpha=plan.alpha), primary)
                              if row["变量与对照"] not in questionable]
                comparison.extend({"调整": "已调整", **row} for row in primary_rows
                                  if row["变量与对照"] not in questionable)
                if comparison:
                    result.tables["同一样本的未调整与调整估计"] = pd.DataFrame(comparison)
                result.notes.append("两类估计使用相同完整样本。OR 会随模型条件改变，两者差值无法单独量化混杂。")
            else:
                result.warnings.append("同一样本的未调整模型未收敛。")
    result.tables["有序模型估计"] = pd.DataFrame(rows)
    result.tables["结果类别样本量"] = pd.DataFrame({"类别（从低到高）": levels,
                                             "记录数": [int((codes == i).sum()) for i in range(len(levels))]})
    result.notes.append("结果自然顺序：" + "、".join(levels) + "。")
    if references:
        result.notes.append("分类解释变量参考类别：" + "、".join(f"{name}＝{level}" for name, level in references.items()) + "。")
    result.warnings.append("完整案例的估计反映当前样本中的条件关联。问卷代表性、未测量混杂和时间先后仍待核实。")
    return result


def regression(d,p,r):
    k=p.kind; y=d[p.outcome]
    if k == "ordinal":
        return ordinal_regression(d, p, r)
    if k in {"two_way_anova","three_way_anova","ancova"}:
        import statsmodels.formula.api as smf
        from statsmodels.stats.anova import anova_lm
        need(p.group and (p.batch or k=="ancova"),"请选择相应的类别因素。")
        factors=[p.group]+([p.batch] if p.batch else [])
        if k=="three_way_anova": need(len(p.covariates)==1,"三因素方差需在协变量选择第三个类别因素。"); factors+=p.covariates
        frame=pd.DataFrame({"y":numeric(d,[p.outcome]).ravel()})
        terms = []
        sum_squares = int(p.options.get("sum_squares", "2"))
        for i, c in enumerate(factors):
            frame[f"f{i}"] = pd.Categorical(d[c].to_numpy())
            terms.append(f"C(f{i}, Sum)" if sum_squares == 3 else f"C(f{i})")
        need(all(2<=frame[f"f{i}"].nunique()<=15 for i in range(len(factors))),"类别因素需 2–15 个水平。")
        formula="y ~ "+" * ".join(terms)
        if k=="ancova":
            need(p.covariates,"协方差分析需至少一个数值协变量。")
            for i,c in enumerate(p.covariates): frame[f"x{i}"]=numeric(d,[c]).ravel(); formula+=f" + x{i}"
        fit=smf.ols(formula,frame).fit(); need(fit.df_resid>0 and np.linalg.matrix_rank(fit.model.exog)==fit.model.exog.shape[1],"设计矩阵秩不足或无残差自由度，检查空组合/混杂。")
        r.tables[f"{'III' if sum_squares == 3 else 'II'}型方差分析"] = anova_lm(fit, typ=sum_squares).reset_index(); coefficients(r,fit)
        r.notes.append("输出内部因素符号按选择顺序 f0/f1/f2 对应："+"、".join(factors)); return r
    need(p.predictors,"请选择数值自变量。")
    need(p.outcome not in p.predictors+p.covariates,"结果与解释变量不能重复。")
    x=numeric(d,p.predictors); names=list(p.predictors)
    if k in {"mediation","moderation","partial_corr"}:
        need(len(p.predictors)==1 and p.covariates,"本方法需一个 X 和指定的数值协变量。")
        c=numeric(d,p.covariates); numeric(d,[p.outcome])
        if k=="partial_corr":
            z=sm.add_constant(c); yr=sm.OLS(y,z).fit().resid; xr=sm.OLS(x[:,0],z).fit().resid
            need(np.std(yr)>0 and np.std(xr)>0 and len(y)>z.shape[1]+2,"残差方差/自由度不足。")
            corr=stats.pearsonr(xr,yr).statistic; dof=len(y)-c.shape[1]-2; t=corr*np.sqrt(dof/max(1e-15,1-corr*corr))
            direction = p.options.get("alternative", "two-sided")
            probability = {"two-sided": 2*stats.t.sf(abs(t), dof), "less": stats.t.cdf(t, dof), "greater": stats.t.sf(t, dof)}[direction]
            r.metrics={"偏相关":float(corr),"自由度":dof,"p":float(probability)}
            r.notes.append(f"备择方向：{direction}。")
            return r
        need(c.shape[1]==1,"中介/调节变量只选择一个。")
        if k=="mediation":
            need(len(d)>=30,"中介 bootstrap 至少 30 个完整样本。")
            need(np.linalg.matrix_rank(np.column_stack([np.ones(len(d)),x[:,0],c[:,0]]))==3,"X 与中介变量存在常数或完全共线性。")
            def indirect(index):
                xx=x[index,0]; mm=c[index,0]; yy=y.to_numpy()[index]
                a=np.linalg.lstsq(np.column_stack([np.ones(len(index)),xx]),mm,rcond=None)[0][1]
                b=np.linalg.lstsq(np.column_stack([np.ones(len(index)),xx,mm]),yy,rcond=None)[0][2]
                return a*b
            rng=np.random.default_rng(p.seed); boots=np.array([indirect(rng.integers(0,len(d),len(d))) for _ in range(p.bootstrap_reps)])
            estimate = float(indirect(np.arange(len(d))))
            lo, hi = np.quantile(boots, [p.alpha/2, 1-p.alpha/2])
            label = "百分位"
            if p.options.get("mediation_interval") == "basic":
                lo, hi = 2*estimate - hi, 2*estimate - lo
                label = "基本"
            r.metrics={"间接效应 a×b":estimate, f"{label}CI下限":float(lo), f"{label}CI上限":float(hi),"bootstrap次数":p.bootstrap_reps}
            r.warnings.append("仅单一连续中介的线性关联模型；bootstrap 区间不建立因果识别。")
            return r
        x=np.column_stack([x[:,0]-x[:,0].mean(),c[:,0]-c[:,0].mean()]); x=np.column_stack([x,x[:,0]*x[:,1]])
        names=[p.predictors[0]+"（中心化）",p.covariates[0]+"（中心化）","交互项"]
    if k=="curve": x=np.column_stack([x,x*x]); names+= [c+"²" for c in p.predictors]
    z=sm.add_constant(x,has_constant="add"); need(len(y)>z.shape[1]+2 and np.linalg.matrix_rank(z)==z.shape[1],"共线性或样本量不足。")
    names=["常数"]+names
    if k in {"ridge","lasso","pls"}:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge,Lasso
        from sklearn.cross_decomposition import PLSRegression
        if k == "ridge":
            model = Ridge(alpha=p.penalty, solver=p.options.get("ridge_solver", "auto"), tol=p.options.get("tolerance", .0001))
        elif k == "lasso":
            model = Lasso(alpha=p.penalty, max_iter=p.options.get("max_iter", 20000), tol=p.options.get("tolerance", .0001))
        else:
            components = min(p.n_components, x.shape[1], len(x) - 1)
            if components != p.n_components:
                r.warnings.append(f"可计算成分数受矩阵维数限制，本次使用 {components} 个。")
            model = PLSRegression(n_components=components, max_iter=p.options.get("max_iter", 500),
                                  tol=p.options.get("tolerance", .000001))
        fit=make_pipeline(StandardScaler(),model).fit(x,numeric(d,[p.outcome]).ravel())
        r.tables["系数（标准化X）"]=pd.DataFrame({"变量":p.predictors,"系数":np.asarray(model.coef_).ravel()})
        r.metrics={"样本内R²（非测试表现）":float(fit.score(x,y))}; r.warnings.append("固定参数拟合；未提供系数显著性或样本外表现。调参/预测评估请使用机器学习类别。")
        return r
    if k=="iv2sls":
        from statsmodels.sandbox.regression.gmm import IV2SLS
        need(len(p.instruments)>=x.shape[1],"工具变量数量不足。")
        iv=sm.add_constant(numeric(d,p.instruments),has_constant="add"); need(np.linalg.matrix_rank(iv)==iv.shape[1],"工具变量共线。")
        fit=IV2SLS(numeric(d,[p.outcome]).ravel(),z,iv).fit()
        if p.options.get("first_stage"):
            need(len(d) > iv.shape[1], "第一阶段工具变量检验缺少自由度。")
            rows = []
            for index, name in enumerate(p.predictors):
                first = sm.OLS(x[:, index], iv).fit()
                rows.append({"变量": name, "第一阶段 R²": first.rsquared, "联合 F": first.fvalue, "p": first.f_pvalue})
            r.tables["第一阶段诊断"] = pd.DataFrame(rows)
        r.warnings.append("当前使用同方差标准误；需另行评估弱工具、外生性和过度识别条件。")
    elif k=="quantile": fit=sm.QuantReg(numeric(d,[p.outcome]).ravel(),z).fit(q=p.quantile,max_iter=p.options.get("max_iter", 5000), vcov=p.options.get("quantile_cov", "robust"))
    elif k=="robust": fit=sm.RLM(numeric(d,[p.outcome]).ravel(),z,M=sm.robust.norms.HuberT(t=p.options.get("huber_t", 1.345))).fit()
    elif k=="multinomial":
        levels=sorted(y.astype(str).unique())
        need(2<=len(levels)<=10 and set(levels)==set(y.astype(str).unique()) and len(set(levels))==len(levels),"请提供完整、不重复的从低到高类别顺序；分类结果最多 10 类。")
        codes=pd.Categorical(y.astype(str),categories=levels,ordered=True).codes
        fit=sm.MNLogit(codes,z).fit(disp=False,maxiter=p.options.get("max_iter", 500))
        need(fit.mle_retvals.get("converged",True),"多分类模型未收敛。")
        r.tables["多分类系数"]=pd.DataFrame(np.asarray(fit.params),index=names,columns=[f"{level} vs {levels[0]}" for level in levels[1:]]).reset_index()
        r.notes.append("类别顺序："+"、".join(levels)); return r
    elif k in {"probit","poisson","negative_binomial"}:
        if k=="probit":
            need(y.nunique()==2 and p.positive_class in set(y.astype(str)),"二元 Probit 需确认事件类别。")
            yy=(y.astype(str)==p.positive_class).astype(int); fit=sm.Probit(yy,z).fit(disp=False,maxiter=p.options.get("max_iter", 500))
        else:
            yy=numeric(d,[p.outcome]).ravel(); need(np.all(yy>=0) and np.all(yy==np.floor(yy)),"计数回归结果需为非负整数。")
            fit=(sm.Poisson(yy,z) if k=="poisson" else sm.NegativeBinomial(yy,z)).fit(disp=False,maxiter=p.options.get("max_iter", 500))
        need(fit.mle_retvals.get("converged",True) and np.isfinite(fit.params).all(),"模型未收敛或参数非有限，检查分离、共线性和事件数。")
        if k=="negative_binomial": names=names+["离散参数 alpha"]
        coefficients(r,fit,names,exponent=k=="poisson"); return r
    else:
        fit=sm.OLS(numeric(d,[p.outcome]).ravel(),z).fit(cov_type=p.options.get("covariance", "HC3"))
        if k=="heteroscedasticity":
            from statsmodels.stats.diagnostic import het_breuschpagan
            lm,pv,f,fp=het_breuschpagan(fit.resid,z,robust=p.options.get("koenker", True)); r.metrics={"LM":lm,"LM p":pv,"F":f,"F p":fp}; return r
    coefficients(r,fit,names); return r


def validated_segments(data, plan, result):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    from .survey import labeled_series

    scored = data[plan.variables].copy()
    for name in plan.ordered_features:
        values = ordered_values(data[name])
        need(values is not None, f"无法确定「{name}」的类别顺序。")
        # Equal steps express ranks of observed bands. Raw values are retained in the profiles.
        scored[name] = values.rank(method="dense")
    matrix = numeric(scored, plan.variables)
    need(60 <= len(matrix) <= 20000 and (matrix.std(axis=0) > 0).all(), "画像需要 60–20,000 条完整记录，各特征须有变异。")
    rng = np.random.default_rng(plan.seed)
    subsets = [rng.choice(len(matrix), size=int(len(matrix) * .8), replace=False) for _ in range(6)]

    def model(count):
        return make_pipeline(StandardScaler(), KMeans(n_clusters=count, n_init=10, random_state=plan.seed))

    candidates = []
    labels_by_count = {}
    with threadpool_limits(limits=1):
        scaled = StandardScaler().fit_transform(matrix)
        for count in range(2, 7):
            labels = model(count).fit_predict(matrix)
            sizes = np.bincount(labels, minlength=count)
            if (sizes == 0).any():
                continue
            score = silhouette_score(scaled, labels, sample_size=min(2000, len(matrix)), random_state=plan.seed)
            stability = np.mean([adjusted_rand_score(labels, model(count).fit(matrix[rows]).predict(matrix)) for rows in subsets])
            suitable = sizes.min() >= max(10, .05 * len(matrix)) and score >= .25 and stability >= .65
            candidates.append({"簇数": count, "最小簇人数": int(sizes.min()), "轮廓系数": score,
                               "重抽样平均ARI": stability, "通过探索筛选": "是" if suitable else "否"})
            labels_by_count[count] = labels
    result.tables["候选簇数与稳定性"] = pd.DataFrame(candidates, columns=[
        "簇数", "最小簇人数", "轮廓系数", "重抽样平均ARI", "通过探索筛选"])
    accepted = [row for row in candidates if row["通过探索筛选"] == "是"]
    result.notes.append("探索筛选采用轮廓系数≥0.25、重抽样平均 ARI≥0.65，最小簇至少 10 人且占比不低于 5%。这些阈值用于筛选画像，没有显著性检验含义。")
    if not accepted:
        result.warnings.append("这组特征未形成同时满足区分度、规模和稳定性要求的画像。")
        return result
    best = max(row["轮廓系数"] for row in accepted)
    selected = next(row for row in accepted if row["轮廓系数"] >= best - .03)
    labels = labels_by_count[selected["簇数"]]
    populations = pd.Series(labels).value_counts()
    sizes = []
    for index, label in enumerate(populations.index, 1):
        members = data.iloc[labels == label]
        row = {"画像": f"群体 {index}", "人数": len(members), "样本占比（%）": 100 * len(members) / len(data)}
        for name in plan.variables:
            if name in plan.ordered_features:
                mode = members[name].mode().iloc[:1]
                label_map = plan.ordered_feature_labels.get(name)
                if label_map:
                    mode = labeled_series(mode, {"survey_encoding": True, "value_labels": label_map})
                row[name] = str(mode.iloc[0])
            else:
                row[name] = float(members[name].median())
        sizes.append(row)
    result.tables["群体画像"] = pd.DataFrame(sizes)
    result.metrics.update({"选定簇数": selected["簇数"], "轮廓系数": selected["轮廓系数"],
                           "重抽样平均ARI": selected["重抽样平均ARI"]})
    result.notes.append("在轮廓系数与最佳值相差不超过 0.03 的可用候选中选较少的簇。画像表列出各簇的定序众数和数值中位数。")
    result.warnings.append("画像取决于输入特征、定序分档的等距秩编码和样本。占比仅适用于纳入聚类的当前记录。")
    return result


def clustering(d,p,r):
    if p.validate_clusters:
        return validated_segments(d, p, r)
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans,DBSCAN,AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    need(len(p.variables)>=2,"至少选择两个数值变量。")
    a=numeric(d,p.variables); need(np.all(a.std(0)>0),"聚类字段不能是常数。")
    need(len(a)<=20000,"聚类上限 20,000 行；分层聚类上限 3,000 行。")
    z=StandardScaler().fit_transform(a); n=max(2,p.n_components)
    if p.kind!="dbscan":need(n<len(a),"簇数应小于样本数。")
    if p.kind=="hierarchical": need(len(a)<=3000,"分层聚类最多 3,000 行。"); model=AgglomerativeClustering(n_clusters=n, linkage=p.options.get("linkage", "ward"))
    elif p.kind=="dbscan": model=DBSCAN(eps=p.penalty, min_samples=p.options.get("min_samples", 5), metric=p.options.get("metric", "euclidean"), n_jobs=1)
    else: model=KMeans(n_clusters=n, n_init=p.options.get("n_init", 10), max_iter=p.options.get("max_iter", 300), tol=p.options.get("tolerance", .0001), random_state=p.seed)
    labels=model.fit_predict(z); r.tables["聚类分配"]=pd.DataFrame({"原行索引":d.index,"簇":labels})
    r.tables["簇中心（原量纲）"]=d[p.variables].assign(簇=labels).groupby("簇").mean().reset_index()
    valid=labels>=0
    if 1<len(set(labels[valid]))<int(valid.sum()): r.metrics["轮廓系数（不含噪声）"]=float(silhouette_score(z[valid],labels[valid],sample_size=min(5000,int(valid.sum())),random_state=p.seed))
    r.metrics["噪声数"]=int((labels<0).sum()); return r


def evaluation(d,p,r):
    fields=p.variables; need(len(fields)>=2,"至少选择两个评价指标。")
    a=numeric(d,fields); n,m=a.shape
    need(set(p.cost_variables)<=set(fields),"成本型指标必须在已选评价指标内。")
    if p.kind=="ahp":
        need(n==m and n>=3 and np.all(a>0),"AHP 输入需为至少 3×3 的正互反判断矩阵，选择相应的矩阵列。")
        need(np.allclose(np.diag(a),1) and np.allclose(a*a.T,1,rtol=.02),"判断矩阵对角为 1，成对元素需互为倒数。")
        vals,vec=np.linalg.eig(a); index=np.argmax(vals.real); lam=vals[index].real; weights=np.abs(vec[:,index].real); weights/=weights.sum()
        ri={3:.58,4:.90,5:1.12,6:1.24,7:1.32,8:1.41,9:1.45,10:1.49}
        need(m in ri,"AHP 当前支持 3–10 个指标。")
        r.metrics={"λmax":lam,"一致性比率CR":max(0.,float((lam-m)/(m-1)/ri[m]))}
        threshold = p.options.get("cr_limit", .1)
        if r.metrics["一致性比率CR"] >= threshold: r.warnings.append(f"CR≥{threshold:g}，应重新审核判断矩阵。")
        r.tables["权重"]=pd.DataFrame({"指标":fields,"权重":weights}); return r
    span=np.ptp(a,axis=0); need(np.all(span>0),"评价指标不可为常数。")
    z=(a-a.min(0))/span
    for i,c in enumerate(fields):
        if c in p.cost_variables:z[:,i]=1-z[:,i]
    q=z/np.maximum(z.sum(0),1e-15); entropy=-(np.where(q>0,q*np.log(np.maximum(q,1e-15)),0)).sum(0)/np.log(n)
    ew=1-entropy; ew=ew/ew.sum() if ew.sum()>0 else np.full(m,1/m)
    weights=np.asarray(p.weights,float) if p.weights else np.full(m,1/m)
    need(len(weights)==m and np.isfinite(weights).all() and np.all(weights>=0) and weights.sum()>0,"自定义权重需与指标数量一致、非负、和大于零。")
    weights=weights/weights.sum()
    k=p.kind
    if k in {"entropy","entropy_topsis"}: weights=ew
    if k=="critic":
        matrix = pd.DataFrame(z).corr(method=p.options.get("criterion_correlation", "pearson")).to_numpy()
        strength=z.std(0,ddof=1)*np.sum(1-matrix,axis=1); need(np.isfinite(strength).all() and strength.sum()>0,"CRITIC 信息量为零，检查重复/完全相关指标。"); weights=strength/strength.sum()
    if k=="cv_weight":
        need(np.all(a>0),"变异系数权重要求严格正值。")
        cv=a.std(0,ddof=1)/a.mean(0); weights=cv/cv.sum()
    r.tables["指标权重"]=pd.DataFrame({"指标":fields,"方向":["成本" if c in p.cost_variables else "效益" for c in fields],"权重":weights})
    score=z@weights
    if k in {"topsis","entropy_topsis"}:
        norm=a/np.linalg.norm(a,axis=0)
        for i,c in enumerate(fields):
            if c in p.cost_variables:norm[:,i]=-norm[:,i]
        v=norm*weights
        distance = 1 if p.options.get("distance") == "manhattan" else 2
        plus = np.linalg.norm(v - v.max(0), ord=distance, axis=1)
        minus = np.linalg.norm(v - v.min(0), ord=distance, axis=1)
        score=minus/np.maximum(plus+minus,1e-15)
    elif k=="grey_relation":
        delta = 1-z
        rho = p.options.get("resolution", .5)
        score = ((delta.min() + rho*delta.max()) / (delta + rho*delta.max())) @ weights
    elif k=="wsr": score=np.column_stack([stats.rankdata(z[:,i]) for i in range(m)]).sum(1)/(n*m)
    elif k=="vikor":
        losses=(1-z)*weights; s=losses.sum(1); rr=losses.max(1)
        v = p.options.get("v", .5)
        score=1-(v*(s-s.min())/max(np.ptp(s),1e-15)+(1-v)*(rr-rr.min())/max(np.ptp(rr),1e-15))
        r.notes.append(f"VIKOR v={v:g}；输出为 1−Q（越大越优），未据此自动确定唯一折中解。")
    elif k=="obstacle":
        loss=(1-z)*weights; share=loss/np.maximum(loss.sum(1,keepdims=True),1e-15)
        r.tables["障碍度"]=pd.DataFrame(share,columns=fields).reset_index(names="对象序号")
    elif k=="coordination":
        need(m==2,"耦合协调当前仅支持两个已归一化子系统指标。")
        c=2*np.sqrt(z[:,0]*z[:,1])/np.maximum(z.sum(1),1e-15); score=np.sqrt(c*(z@weights))
    elif k=="mds":
        from sklearn.manifold import MDS
        need(n<=1000,"MDS 最多 1,000 个评价对象。")
        dimensions = p.options.get("dimensions", 2)
        need(dimensions < n, "MDS 维数必须小于有效评价对象数。")
        coords = MDS(n_components=dimensions, random_state=p.seed, n_init=p.options.get("n_init", 2)).fit_transform(z)
        r.tables["MDS坐标"] = pd.DataFrame(coords, columns=[f"维度{i + 1}" for i in range(dimensions)])
        return r
    r.tables["评价得分"]=pd.DataFrame({"原行索引":d.index,"得分":score,"名次":stats.rankdata(-score,method=p.options.get("ranking_ties", "min")).astype(int)})
    r.notes.append("标准化、方向、权重与评价对象范围均影响排序，得分不是统计显著性。")
    return r


def regular_calendar(values):
    need(pd.api.types.is_datetime64_any_dtype(values), "跨期预测需要已识别为日期的历史时间字段。")
    dates = pd.DatetimeIndex(values).sort_values()
    need(len(dates) >= 3 and dates.is_unique and not dates.hasnans, "历史日期需完整、唯一，每个时点须有一条同口径记录。")
    frequency = pd.infer_freq(dates)
    need(frequency is not None, "历史日期间隔不一致。请按明确的周期汇总，并核对缺失时点。")
    return pd.DatetimeIndex(dates, freq=frequency)


def validated_time_forecast(data, plan, result):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    dates = regular_calendar(data[plan.time])
    series = numeric(data.sort_values(plan.time), [plan.outcome]).ravel()
    horizon = plan.horizon
    n = len(series)
    need(result.n_dropped == 0 and n >= 24 + 3 * horizon and np.ptp(series) > 0,
         f"跨期预测需要至少 {24+3*horizon} 条连续、有效且存在变化的观测。")

    def predict(kind, train):
        if kind == "末值":
            return np.repeat(train[-1], horizon)
        if kind == "历史漂移":
            return train[-1] + np.arange(1, horizon+1) * (train[-1]-train[0]) / (len(train)-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(train, order=(1, 1, 0)).fit(disp=False, maxiter=200)
        need(model.mle_retvals.get("converged", False), "ARIMA 候选未收敛。")
        return np.asarray(model.forecast(horizon))

    scores = []
    for kind in ("末值", "历史漂移", "ARIMA(1,1,0)"):
        errors = []
        try:
            for origin in (n - 3*horizon, n - 2*horizon):
                forecast = predict(kind, series[:origin])
                need(np.isfinite(forecast).all(), "候选产生非有限预测。")
                errors.append(float(np.abs(forecast - series[origin:origin+horizon]).mean()))
        except (ValueError, np.linalg.LinAlgError):
            continue
        scores.append((kind, float(np.mean(errors))))
    result.tables["按时间滚动验证"] = pd.DataFrame(scores, columns=["方法", "验证MAE"])
    kind = min(scores, key=lambda row: row[1])[0]
    holdout = series[n-horizon:]
    test = predict(kind, series[:n-horizon])
    baseline = float(np.abs(holdout - series[n-horizon-1]).mean())
    mae = float(np.abs(holdout - test).mean())
    result.tables["末段留出对照"] = pd.DataFrame([{"方法": kind, "MAE": mae}, {"方法": "末值基线", "MAE": baseline}])
    result.method = f"跨期预测 · {kind}"
    result.metrics.update({"预测跨度（期）": horizon, "留出MAE": mae, "末值基线MAE": baseline})
    result.notes.append("使用两个历史起点按请求跨度比较方法，最后一段完全留出。通过比较后用全部历史数据重新估计。")
    if mae > baseline:
        result.warnings.append("选定候选在末段留出检验中弱于末值基线。这次报告保留误差对照，暂缓给出外推值。")
    else:
        future = predict(kind, series)
        future_dates = pd.date_range(start=dates[-1], periods=horizon+1, freq=dates.freq)[1:]
        result.tables["未来分期预测"] = pd.DataFrame({"时点": future_dates.map(str), "点预测": future})
        result.warnings.append("该结果为点预测。区间、结构变化与外部冲击尚未评估。")
    return result


def time_series(d,p,r):
    if p.validate_forecast:
        return validated_time_forecast(d, p, r)
    from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf,grangercausalitytests,coint
    if p.time:
        need(d[p.time].is_unique,"时间字段必须唯一；重复时点不能当单条时间序列。")
        if p.time in numeric_columns(d): t=d[p.time].to_numpy(float)
        else:
            parsed=pd.to_datetime(d[p.time],errors="coerce"); need(parsed.notna().all(),"时间字段无法解析。"); t=parsed.astype("int64").to_numpy()
        order=np.argsort(t); t=t[order]; delta=np.diff(t)
        need(np.allclose(delta,delta[0],rtol=1e-5),"时间间隔不规则，请先明确时间频率并整理缺失时点。")
        d=d.iloc[order].copy()
    y=numeric(d,[p.outcome]).ravel(); need(len(y)>=20 and np.std(y)>0,"时间序列需至少 20 个非恒定有效观测。")
    need(r.n_dropped==0,"时间序列不自动删除缺失时点，请先明确处理缺失的规则。")
    if p.kind=="adf":
        fit=adfuller(y, regression=p.options.get("trend", "c"), autolag=p.options.get("autolag", "AIC")); r.metrics={"ADF":fit[0],"p":fit[1],"滞后阶数":fit[2]}
    elif p.kind=="kpss":
        fit=kpss(y,regression=p.options.get("trend", "c"),nlags="auto"); r.metrics={"KPSS":fit[0],"p（表格界限内）":fit[1],"滞后阶数":fit[2]}
    elif p.kind=="ljung_box":
        from statsmodels.stats.diagnostic import acorr_ljungbox
        max_lag = min(p.lags, len(y) // 4)
        degrees = p.options.get("model_df", 0)
        need(degrees < max_lag, "模型消耗自由度须小于计算的最大滞后。")
        r.tables["Ljung–Box"] = acorr_ljungbox(y, lags=range(degrees + 1, max_lag + 1), model_df=degrees, return_df=True).reset_index()
    elif p.kind=="acf_pacf":
        lags=min(p.options.get("max_lag", 30),len(y)//2-1); r.tables["自相关"]=pd.DataFrame({"滞后":range(lags+1),"ACF":acf(y,nlags=lags),"PACF":pacf(y,nlags=lags, method=p.options.get("pacf_method", "ywadjusted"))})
    elif p.kind in {"arima","sarima"}:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        need(len(p.order)==3 and all(0<=i<=5 for i in p.order),"ARIMA 阶数为三个 0–5 的整数。")
        seasonal = tuple(p.options.get(f"seasonal_{key}", default) for key, default in (("p", 1), ("d", 0), ("q", 0))) + (p.season,) if p.kind == "sarima" else (0,0,0,0)
        need(not seasonal[3] or any(seasonal[:3]), "季节模型至少需要一个非零季节阶数。")
        if p.kind=="sarima": need(len(y)>=3*p.season,"季节模型至少需要三个完整周期。")
        fit=SARIMAX(y,order=p.order,seasonal_order=seasonal, trend=p.options.get("trend", "n")).fit(disp=False,maxiter=p.options.get("max_iter", 300))
        need(fit.mle_retvals.get("converged",True),"时间序列模型未收敛。")
        forecast=fit.get_forecast(p.horizon); ci=np.asarray(forecast.conf_int(alpha=p.alpha))
        r.tables["预测"]=pd.DataFrame({"未来步数":np.arange(1,p.horizon+1),"预测":np.asarray(forecast.predicted_mean),"区间下限":ci[:,0],"区间上限":ci[:,1]}); r.metrics={"AIC":float(fit.aic)}
        r.warnings.append("未进行滚动样本外验证；预测区间依赖模型设定。")
        if p.kind == "sarima":
            r.notes.append(f"季节阶数为 {seasonal}。")
    elif p.kind=="seasonal":
        from statsmodels.tsa.seasonal import seasonal_decompose
        need(len(y)>=2*p.season,"季节分解至少需要两个完整周期。")
        model = p.options.get("seasonal_model", "additive")
        need(model != "multiplicative" or np.all(y > 0), "乘法季节分解要求序列均为正值。")
        fit=seasonal_decompose(y,model=model,period=p.season)
        r.tables["季节分解"]=pd.DataFrame({"序号":range(len(y)),"观测":y,"趋势":fit.trend,"季节":fit.seasonal,"残差":fit.resid})
    else:
        need(len(p.predictors)==1,"需选择一个数值解释序列。")
        x=numeric(d,p.predictors).ravel()
        if p.kind=="cointegration": test=coint(y,x, trend=p.options.get("trend", "c"), autolag=p.options.get("autolag", "aic")); r.metrics={"协整统计量":test[0],"p":test[1]}
        else:
            fit=grangercausalitytests(np.column_stack([y,x]),maxlag=p.lags)
            label = p.options.get("granger_test", "F")
            key = "ssr_ftest" if label == "F" else "ssr_chi2test"
            r.tables["格兰杰检验"] = pd.DataFrame([{"滞后": lag, label: value[0][key][0], "p": value[0][key][1]}
                                                  for lag, value in fit.items()])
    if p.kind == "adf":
        r.notes.append("ADF 的原假设为序列有单位根。")
    elif p.kind == "kpss":
        r.notes.append("KPSS 的原假设为水平平稳。")
    r.plot_data=d
    return r


def survival(d,p,r):
    need(p.time and p.event,"请选择时间和事件字段。")
    t=numeric(d,[p.time]).ravel(); e=numeric(d,[p.event]).ravel()
    need(np.all(t>=0) and np.isin(e,[0,1]).all() and e.sum()>0,"随访时间非负；事件为 0/1，至少一例事件。")
    if p.kind=="kaplan_meier":
        from statsmodels.duration.survfunc import SurvfuncRight
        fit=SurvfuncRight(t,e)
        table = pd.DataFrame({"时间":fit.surv_times,"生存率":fit.surv_prob,"标准误":fit.surv_prob_se,"风险集":fit.n_risk,"事件数":fit.n_events})
        if p.options.get("survival_ci"):
            level = p.options.get("confidence_level", .95)
            margin = stats.norm.ppf((1 + level) / 2) * table["标准误"]
            table[f"{level:.1%} CI 下限"] = (table["生存率"] - margin).clip(lower=0)
            table[f"{level:.1%} CI 上限"] = (table["生存率"] + margin).clip(upper=1)
            r.notes.append("Greenwood 标准误的点态正态近似区间；极端生存率或少量风险记录下需谨慎。")
        r.tables["KM生存函数"] = table
    else:
        from statsmodels.duration.hazard_regression import PHReg
        need(p.predictors,"Cox 需数值协变量。")
        x=numeric(d,p.predictors); need(len(d)>x.shape[1]+5 and e.sum()>=max(10,5*x.shape[1]),"Cox 事件数/样本不足。")
        fit=PHReg(t,x,status=e,ties=p.options.get("ties", "breslow")).fit()
        coefficients(r,fit,p.predictors,exponent=True)
        r.warnings.append("未自动验证比例风险假设，应用前须按研究设计进一步诊断。")
    return r


def machine_learning(d,p,r):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler,LabelEncoder
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,mean_squared_error,mean_absolute_error,r2_score,confusion_matrix,roc_auc_score
    need(p.predictors and p.outcome not in p.predictors,"请选择独立于结果列的特征。")
    preprocess = StandardScaler()
    if p.validate_prediction and p.categorical_predictors:
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        categories = [i for i, name in enumerate(p.predictors) if name in p.categorical_predictors]
        measures = [i for i in range(len(p.predictors)) if i not in categories]
        x = d[p.predictors].to_numpy(dtype=object, copy=True)
        x[:, categories] = d[p.categorical_predictors].astype(str).to_numpy()
        preprocess = ColumnTransformer([("类别", OneHotEncoder(handle_unknown="ignore"), categories),
                                        ("数值", StandardScaler(), measures)])
    else:
        x = numeric(d, p.predictors)
    need(len(x)>=30,"机器学习至少需要 30 个完整样本。")
    classification=p.task=="classification"
    need(p.kind not in {"ml_nb","ml_logistic"} or classification,"朴素贝叶斯与 logistic 当前仅支持分类。")
    if classification:
        encoder=LabelEncoder(); y=encoder.fit_transform(d[p.outcome].astype(str)); counts=np.bincount(y)
        need(2<=len(counts)<=30 and counts.min()>=4,"分类需 2–30 类且每类至少 4 例。")
        r.tables["类别编码"]=pd.DataFrame({"编码":range(len(encoder.classes_)),"类别":encoder.classes_})
    else:y=numeric(d,[p.outcome]).ravel()
    indexes=np.arange(len(y))
    train,test=train_test_split(indexes,test_size=p.test_fraction,random_state=p.seed,stratify=y if classification else None)
    need(not classification or len(test)>=len(counts),"测试样本不足以覆盖全部类别。")
    if p.validate_prediction and classification:
        need(set(y[train]) == set(y[test]) == set(y), "训练集和测试集都需要覆盖全部结果类别。")
    k=p.kind
    if k=="ml_tree":
        from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
        model=(DecisionTreeClassifier if classification else DecisionTreeRegressor)(**tree_parameters(p), random_state=p.seed)
    elif k in {"ml_forest","ml_extra"}:
        from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor
        cls=(RandomForestClassifier if classification else RandomForestRegressor) if k=="ml_forest" else (ExtraTreesClassifier if classification else ExtraTreesRegressor)
        model=cls(**tree_parameters(p), random_state=p.seed)
    elif k=="ml_knn":
        from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
        neighbors = p.options.get("n_neighbors") or min(5, len(train))
        need(neighbors <= len(train), "邻居数 K 不得大于训练集样本量。")
        model=(KNeighborsClassifier if classification else KNeighborsRegressor)(n_neighbors=neighbors, weights=p.options.get("weights", "uniform"))
    elif k=="ml_nb":
        from sklearn.naive_bayes import GaussianNB
        model=GaussianNB(var_smoothing=p.options.get("var_smoothing", 1e-9))
    elif k=="ml_svm":
        from sklearn.svm import SVC,SVR
        need(len(y)<=20000,"核 SVM 最多 20,000 行。")
        kernel = {key: p.options.get(key, default) for key, default in (("kernel", "rbf"), ("gamma", "scale"), ("degree", 3))}
        model=SVC(C=p.penalty,probability=True,random_state=p.seed,**kernel) if classification else SVR(C=p.penalty,**kernel)
    elif k=="ml_mlp":
        from sklearn.neural_network import MLPClassifier,MLPRegressor
        hidden = tuple(size for size in (p.options.get("first_layer", 32), p.options.get("second_layer", 16)) if size)
        model = (MLPClassifier if classification else MLPRegressor)(
            hidden_layer_sizes=hidden, max_iter=p.options.get("max_iter", 600),
            activation=p.options.get("activation", "relu"), learning_rate_init=p.options.get("learning_rate_init", .001),
            random_state=p.seed)
    elif k=="ml_logistic":
        from sklearn.linear_model import LogisticRegression
        model=LogisticRegression(C=p.penalty,max_iter=p.options.get("max_iter", 1000),tol=p.options.get("tolerance", .0001),random_state=p.seed)
    elif k in {"ml_gbdt","ml_adaboost"}:
        from sklearn.ensemble import GradientBoostingClassifier,GradientBoostingRegressor,AdaBoostClassifier,AdaBoostRegressor
        cls=(GradientBoostingClassifier if classification else GradientBoostingRegressor) if k=="ml_gbdt" else (AdaBoostClassifier if classification else AdaBoostRegressor)
        parameters = {"n_estimators": p.options.get("n_estimators", 100),
                      "learning_rate": p.options.get("learning_rate", .1 if k == "ml_gbdt" else 1.)}
        if k == "ml_gbdt":
            parameters.update(max_depth=p.options.get("max_depth", 3), subsample=p.options.get("subsample", 1.))
        model=cls(**parameters, random_state=p.seed)
    elif k=="ml_xgboost":
        from xgboost import XGBClassifier,XGBRegressor
        model=(XGBClassifier if classification else XGBRegressor)(n_estimators=p.options.get("n_estimators", 100), max_depth=p.options.get("max_depth", 4),
                learning_rate=p.options.get("learning_rate", .3), subsample=p.options.get("subsample", 1.),
                colsample_bytree=p.options.get("colsample_bytree", 1.), random_state=p.seed, n_jobs=1)
    elif k=="ml_lightgbm":
        from lightgbm import LGBMClassifier,LGBMRegressor
        model=(LGBMClassifier if classification else LGBMRegressor)(n_estimators=p.options.get("n_estimators", 100), num_leaves=p.options.get("num_leaves", 15),
                learning_rate=p.options.get("learning_rate", .1), min_child_samples=p.options.get("min_child_samples", 20),
                verbosity=-1, random_state=p.seed,n_jobs=1)
    elif k=="ml_catboost":
        from catboost import CatBoostClassifier,CatBoostRegressor
        model=(CatBoostClassifier if classification else CatBoostRegressor)(iterations=p.options.get("n_estimators", 100),depth=p.options.get("depth", 4),learning_rate=p.options.get("learning_rate"),verbose=False,random_seed=p.seed,thread_count=1,allow_writing_files=False)
    else:need(False,"未绑定分类/回归算法。")
    from sklearn.pipeline import Pipeline
    fit=Pipeline([("features", preprocess), ("model", model)])
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if p.validate_prediction:
            from sklearn.dummy import DummyClassifier, DummyRegressor
            from sklearn.linear_model import Ridge
            from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

            if classification:
                from sklearn.ensemble import RandomForestClassifier

                folds = min(5, int(np.bincount(y[train]).min()))
                need(folds >= 2 and k == "ml_logistic", "训练集暂不支持所选方法的分层交叉验证。")
                splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=p.seed)
                forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=4, random_state=p.seed, n_jobs=1)
                linear_grid = {"model": [model], "model__C": [p.comparison_logistic_c] if p.comparison_logistic_c else [.1, 1, 10]}
                scoring, metric = "balanced_accuracy", balanced_accuracy_score
                baseline = DummyClassifier(strategy="most_frequent")
            else:
                folds = 5
                need(k == "ml_forest", "当前自动连续值预测仅支持岭回归与随机森林的验证。")
                splitter = KFold(n_splits=folds, shuffle=True, random_state=p.seed)
                linear_grid = {"model": [Ridge()], "model__alpha": [10., 1., .1]}
                forest = model
                scoring, metric = "neg_mean_absolute_error", mean_absolute_error
                baseline = DummyRegressor(strategy="median")
            fold_train = len(train) - int(np.ceil(len(train) / folds))
            leaf = forest.min_samples_leaf
            depth_cap = max(2, min(10, int(np.log2(max(2, fold_train // leaf)))))
            depths = sorted({min(3, depth_cap), depth_cap})
            if not classification and "max_depth" in p.options:
                depths = [p.options["max_depth"]]
            grid = [linear_grid, {"model": [forest], "model__max_depth": depths}]

            def choose_parsimonious(results):
                scores = results["mean_test_score"]
                best = int(np.argmax(scores))
                threshold = scores[best] - results["std_test_score"][best] / np.sqrt(folds)
                return int(np.flatnonzero(scores >= threshold)[0])

            search = GridSearchCV(fit, grid, scoring=scoring, cv=splitter, refit=choose_parsimonious, error_score="raise")
            search.fit(x[train], y[train])
            fit = search.best_estimator_
            model = fit.steps[-1][1]
            selected_kind = {"LogisticRegression": "ml_logistic", "Ridge": "ridge",
                             "RandomForestClassifier": "ml_forest", "RandomForestRegressor": "ml_forest"}
            r.method = f"{method_path(selected_kind[type(model).__name__])} · {'分类' if classification else '连续值'}预测"
            baseline.fit(x[train], y[train])
            score_label = "平衡准确率" if classification else "MAE"
            comparison = []
            for index, (params, score) in enumerate(zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])):
                selected_model = params.get("model", model)
                settings = "、".join(f"{key.split('__')[-1]}={value}" for key, value in params.items() if "__" in key)
                comparison.append({"候选": type(selected_model).__name__, "参数": settings,
                                   score_label: score if classification else -score,
                                   "折间标准误（近似）": search.cv_results_["std_test_score"][index] / np.sqrt(folds),
                                   "是否采用": "是" if index == search.best_index_ else ""})
            r.tables["仅训练集交叉验证"] = pd.DataFrame(comparison)
            r.tables["独立测试集基线对照"] = pd.DataFrame([
                {"方法": "训练集多数类" if classification else "训练集结果中位数",
                 score_label: float(metric(y[test], baseline.predict(x[test])))},
                {"方法": type(model).__name__, score_label: float(metric(y[test], fit.predict(x[test])))},
            ])
            r.notes.append(f"训练集内 {folds} 折选择参数。各折单独拟合预处理；随机种子 {p.seed}，留出 {p.test_fraction:.0%} 测试样本只用于评估。")
            r.notes.append(f"采用 {r.method}，实际候选参数 {comparison[search.best_index_]['参数']}。"
                           f"优化指标为{score_label}。在最优训练验证得分的一个估算标准误内，优先线性模型、较强正则或较浅的树。")
        else:
            fit.fit(x[train],y[train])
    for warning in recorded:
        if "converg" in str(warning.message).lower():r.warnings.append("训练出现未收敛提示，请检查参数、特征和样本规模。")
    pred=fit.predict(x[test]); actual=y[test]
    if classification:
        r.metrics={"测试准确率":accuracy_score(actual,pred),"测试平衡准确率":balanced_accuracy_score(actual,pred),"测试宏平均F1":f1_score(actual,pred,average="macro",zero_division=0)}
        r.tables["测试混淆矩阵"]=pd.DataFrame(confusion_matrix(actual,pred,labels=np.arange(len(counts))),columns=encoder.classes_).reset_index(names="真实类别编码")
        if len(counts)==2 and hasattr(fit,"predict_proba"):r.metrics["测试ROC AUC（编码1为事件）"]=roc_auc_score(actual,fit.predict_proba(x[test])[:,1])
        actual=encoder.inverse_transform(actual); pred=encoder.inverse_transform(pred.astype(int))
    else:r.metrics={"测试RMSE":float(np.sqrt(mean_squared_error(actual,pred))),"测试MAE":mean_absolute_error(actual,pred),"测试R²":r2_score(actual,pred)}
    if getattr(model, "oob_score", False):
        r.metrics["训练集袋外准确率" if classification else "训练集袋外 R²"] = float(model.oob_score_)
        r.notes.append("袋外指标来自训练集中未进入相应树抽样的观测；独立测试集指标单独列出。")
        if any("oob" in str(item.message).lower() for item in recorded):
            r.warnings.append("部分训练记录缺少袋外预测，建议增加树数量后再比较。")
    r.metrics.update({"训练样本数":len(train),"测试样本数":len(test)})
    r.tables["测试集预测"]=pd.DataFrame({"原行索引":d.index[test],"实际":actual,"预测":pred})
    r.tables["样本划分"]=pd.DataFrame({"原行索引":d.index,"用途":np.where(np.isin(indexes,test),"测试","训练")})
    if hasattr(model,"feature_importances_") and not p.categorical_predictors:
        r.tables["特征重要性"]=pd.DataFrame({"特征":p.predictors,"重要性":model.feature_importances_})
    r.warnings.append("预测表现来自本数据的单次留出测试，外部可用性及业务使用阈值仍需独立验证。"
                      if p.validate_prediction else "使用固定参数与单次随机划分。尚缺训练内调参、外部验证及使用场景验证。")
    return r
