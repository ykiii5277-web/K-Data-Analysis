"""Variable requirements for the methods that consume questionnaire and research data."""
import pandas as pd

from .catalog import METHODS
from .special_catalog import SPECIAL
from .survey import ordinal_codes
from .variable_info import TYPE_LABELS, variable_type


NUMERIC = {"numeric", "duration"}
CATEGORIES = {"nominal", "ordinal", "binary"}
SCALE_METHODS = {"reliability", "item_analysis", "harman", "rwg", "pca", "factor_analysis", "efa"}
FLAG_METHODS = {"multiple_response", "cochran_q", "apriori"}
RANK_METHODS = {"nonparametric", "friedman"}
ADJUSTED_MODELS = {"group_comparison", "anova", "regression", "logistic", "ordinal"}
TABLE_METHODS = {"crosstab", "medical_chi", "kappa", "correspondence"}
BINARY_TABLES = {"fisher", "odds_ratio", "mcnemar"}
PAIRED_COLUMNS = {"kappa", "mcnemar", "cochran_q"}
VARIABLE_ONLY = SCALE_METHODS | FLAG_METHODS | {
    "icc", "kmeans", "hierarchical", "dbscan", "kaplan_meier", "cox",
    "viz_heatmap", "viz_radar", "viz_forest",
} | {key for key, method in METHODS.items() if method.category=="综合评价"}

REQUIREMENTS = {
    "numeric": "数值或时长", "predictor": "数值、时长或明确的 0/1 指示",
    "category": "定类、定序或二分类", "binary": "恰有两个有效类别",
    "rank": "数值、时长或顺序明确的定序", "score": "数值或已核实计分的定序",
    "flag": "值为 0/1 的二分类或数值", "ordinal": "定序",
    "time": "日期时间或数值时间", "text": "文本",
    "frequency": "定类、定序、二分类或数值", "subject": "标识",
    "adjustment": "数值、时长或分类变量", "count": "非负整数计数", "nps": "0–10 的实际推荐评分",
    "label": "对象标识或类别字段，也可用整数编码",
    "event_count": "0/1 事件字段或非负整数计数",
}
ROLE_LABELS = {"outcome":"主要变量", "group":"分组", "batch":"批次", "predictors":"自变量",
               "covariates":"协变量", "variables":"分析变量", "subject":"样本 ID", "time":"时间",
               "event":"事件", "instruments":"工具变量", "cost_variables":"成本指标"}


def role_requirement(method, role, *, correlation="pearson", task="classification"):
    if method in SPECIAL and role in SPECIAL[method].fields:
        return SPECIAL[method].fields[role][3]
    if role=="outcome":
        if method=="frequency":
            return "frequency"
        if method in TABLE_METHODS | {"multinomial", "viz_pie", "viz_pareto"}:
            return "category"
        if method in BINARY_TABLES | {"logistic", "probit", "viz_roc"}:
            return "binary"
        if method=="ordinal":
            return "ordinal"
        if method=="viz_wordcloud":
            return "text"
        if method in RANK_METHODS or (method in {"correlation","retest"} and correlation=="spearman"):
            return "rank"
        if method.startswith("ml_") and task=="classification":
            return "category"
        if method in {"poisson","negative_binomial"}:
            return "count"
        if method=="nps":
            return "nps"
        return "numeric"
    if role in {"group","batch"}:
        return "binary" if role=="group" and method in BINARY_TABLES else "category"
    if role=="variables":
        if method in FLAG_METHODS:
            return "flag"
        if method in SCALE_METHODS:
            return "score"
        return "frequency" if method=="frequency" else "numeric"
    if role=="covariates":
        return "category" if method=="three_way_anova" else "adjustment" if method in ADJUSTED_MODELS else "numeric"
    if role=="predictors":
        if method in {"correlation","retest"}:
            return "rank" if correlation=="spearman" else "numeric"
        return "numeric" if method in {"viz_scatter","viz_quadrant","viz_bubble","viz_line","viz_roc","bland_altman","granger","cointegration","partial_corr"} else "predictor"
    if role=="time":
        return "numeric" if method in {"kaplan_meier","cox"} else "time"
    return {"event":"flag", "subject":"subject"}.get(role, "numeric")


def ordered_values(series):
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series
    labels=series.astype("string").str.strip()
    codes=ordinal_codes(labels.dropna().unique())
    return labels.map(codes) if codes else None


def _numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _flag(series):
    valid=series.dropna()
    return not valid.empty and (pd.api.types.is_bool_dtype(series) or (_numeric(series) and valid.isin([0,1]).all()))


def eligible(series, info, requirement):
    key=variable_type(info)
    numeric=key in NUMERIC and _numeric(series)
    if requirement=="numeric":
        return numeric
    if requirement=="category":
        return key in CATEGORIES
    if requirement=="label":
        return key in CATEGORIES | {"identifier", "text"} or (numeric and series.dropna().mod(1).eq(0).all())
    if requirement=="event_count":
        return (key in NUMERIC | {"binary"} and _flag(series)
                or numeric and series.dropna().ge(0).all() and series.dropna().mod(1).eq(0).all())
    if requirement=="binary":
        return key in CATEGORIES and series.nunique()==2
    if requirement in {"rank","score"}:
        return numeric or (key=="ordinal" and ordered_values(series) is not None)
    if requirement=="ordinal":
        return key=="ordinal"
    if requirement=="flag":
        return key in NUMERIC | {"binary"} and _flag(series)
    if requirement=="predictor":
        return numeric or (key=="binary" and _flag(series))
    if requirement=="time":
        return numeric or (key=="datetime" and pd.api.types.is_datetime64_any_dtype(series))
    if requirement=="frequency":
        return key in CATEGORIES or numeric
    if requirement=="adjustment":
        return key in CATEGORIES or numeric
    if requirement=="count":
        return numeric and series.dropna().ge(0).all() and series.dropna().mod(1).eq(0).all()
    if requirement=="nps":
        return key=="numeric" and _numeric(series) and series.dropna().isin(range(11)).all()
    return key=={"subject":"identifier","text":"text"}[requirement]


def needs_outcome(method, variables=()):
    if method in SPECIAL:
        return "outcome" in SPECIAL[method].fields
    return method not in VARIABLE_ONLY and not (variables and method in {"frequency","descriptive","classified_summary"})


def categorized_covariates(columns, book):
    return [column for column in columns if variable_type(book.get(column,{})) in CATEGORIES]


def prepare_variable_data(frame, plan, book, *, final=True):
    """Check semantic roles before numeric conversion or any statistical computation."""
    method=plan.kind
    correlation=plan.correlation_method
    task=getattr(plan,"task","classification")
    validated_prediction = getattr(plan, "validate_prediction", False)
    validated_clusters = getattr(plan, "validate_clusters", False)
    roles={role:getattr(plan,role,None) for role in ROLE_LABELS}
    uses_outcome=needs_outcome(method,plan.variables)
    if not uses_outcome:
        roles["outcome"]=None
    errors, updates = [], {}
    if uses_outcome and not roles["outcome"]:
        errors.append("请先选择符合此方法的主要变量。")
    for role, values in roles.items():
        requirement=role_requirement(method,role,correlation=correlation,task=task)
        if validated_prediction and role == "predictors":
            requirement = "adjustment"
        if validated_clusters and role == "variables":
            requirement = "rank"
        for column in ([values] if isinstance(values,str) else values or []):
            if column not in frame or column not in book:
                errors.append(f"{ROLE_LABELS[role]}“{column}”不存在。")
                continue
            series,info=frame[column],book[column]
            key=variable_type(info)
            if not eligible(series,info,requirement):
                errors.append(f"{ROLE_LABELS[role]}“{column}”为{TYPE_LABELS[key]}。此位置需要{REQUIREMENTS[requirement]}。")
            elif requirement=="score" and key=="ordinal" and final and not getattr(plan,"scale_confirmed",False):
                errors.append(f"请先核实“{column}”的量表计分和方向，再勾选题项确认。")
            elif requirement in {"rank","score"} and key=="ordinal" and not _numeric(series) and not validated_clusters:
                updates[column]=ordered_values(series)
            elif requirement in {"flag","predictor"} and pd.api.types.is_bool_dtype(series):
                updates[column]=series.astype("Int64")
    if errors:
        raise ValueError("\n".join(dict.fromkeys(errors)))
    return frame.assign(**updates) if updates else frame
