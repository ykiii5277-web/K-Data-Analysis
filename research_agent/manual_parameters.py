"""Describe the inputs and editable parameters of the manual analysis form."""
from math import isfinite

from .analysis_types import PAIRED_COLUMNS, SCALE_METHODS, needs_outcome
from .catalog import METHODS
from .special_catalog import SPECIAL


SUMMARY_METHODS = {"frequency", "descriptive", "classified_summary"}
PAIRED_METHODS = {"paired_t", "wilcoxon", "friedman", "repeated_anova"}
INDEPENDENT_METHODS = {
    "anova", "independent_t", "nonparametric", "crosstab", "medical_chi", "fisher", "odds_ratio",
    "correlation", "retest", "regression", "logistic", "one_sample", "levene", "two_sample_ks",
    "permutation", "sign_test", "one_wilcoxon", "tukey", "partial_corr", "mediation", "moderation",
    "quantile", "multinomial", "ordinal", "two_way_anova", "three_way_anova", "ancova", "probit",
    "poisson", "negative_binomial", "cox", "kaplan_meier", "robust", "ols", "heteroscedasticity", "iv2sls",
    "viz_error", "viz_forest",
}
ALPHA_METHODS = INDEPENDENT_METHODS - {"multinomial", "kaplan_meier"} | PAIRED_METHODS | PAIRED_COLUMNS | {
    "descriptive", "normality", "runs", "arima", "sarima", "adf", "kpss", "ljung_box", "granger",
    "cointegration", "viz_error", "viz_forest",
}
ALPHA_METHODS |= {kind for kind in SPECIAL if kind.startswith(("power_", "meta_", "bayes_", "mixed_", "qc_"))}
SEED_METHODS = {"correlation", "retest", "permutation", "mediation", "pca", "factor_analysis", "efa",
                "kmeans", "hierarchical", "dbscan", "mds"}
SEED_METHODS |= {kind for kind in SPECIAL if kind.startswith(("qc_", "bayes_", "latent_"))}
CLASSIFICATION_ONLY = {"ml_nb", "ml_logistic"}
SINGLE_PREDICTOR = {"correlation", "retest", "mediation", "moderation", "partial_corr", "bland_altman",
                    "viz_scatter", "viz_quadrant", "viz_bubble", "viz_line", "viz_roc", "granger", "cointegration"}
SINGLE_COVARIATE = {"mediation", "moderation", "three_way_anova"}
XY_METHODS = {"viz_scatter", "viz_line", "viz_quadrant", "viz_bubble"}
OPTIONAL_GROUP = {"descriptive", "viz_hist", "viz_box", "viz_violin", "viz_error"} | XY_METHODS
FIELD_ROLES = ("outcome", "variables", "group", "predictors", "covariates", "batch", "time", "event", "instruments", "cost_variables")
PLAN_PARAMETERS = {
    "components": ("n_components", "成分数"), "reference": ("test_value", "检验参考值"),
    "holdout": ("test_fraction", "测试集比例"), "forecast": ("horizon", "预测步数"),
    "lags": ("lags", "最大滞后"), "season": ("season", "每周期观测数"),
    "order": ("order", "ARIMA 阶数"), "bootstrap": ("bootstrap_reps", "重抽样次数"),
    "quantile": ("quantile", "分位点"), "penalty": ("penalty", "正则强度"),
    "support": ("min_support", "最小支持度"), "weights": ("weights", "指标权重"),
    "positive": ("positive_class", "事件类别"), "order_categories": ("category_order", "类别顺序"),
    "corr": ("correlation_method", "相关方法"), "task": ("task", "任务类型"),
}


def parameter_labels(kind):
    roles = set(METHODS[kind].roles) if kind in METHODS else set()
    labels = {name: label for role, (name, label) in PLAN_PARAMETERS.items() if role in roles}
    if kind in ALPHA_METHODS:
        labels["alpha"] = "显著性水平 α"
    if kind in SEED_METHODS or kind.startswith("ml_"):
        labels["seed"] = "随机种子"
    if kind in {"kmeans", "hierarchical"}:
        labels["n_components"] = "簇数"
    if kind == "rwg":
        labels["test_value"] = "量尺类别数"
    if kind == "dbscan":
        labels["penalty"] = "邻域半径 eps"
    if kind in {"ml_logistic", "ml_svm"}:
        labels["penalty"] = "正则参数 C"
    elif kind.startswith("ml_"):
        labels.pop("penalty", None)
    return labels


def parameter_captions(plan):
    from .analysis_options import option_captions

    values = {"classification": "分类", "regression": "回归"}
    captions = []
    for name, label in parameter_labels(plan.kind).items():
        if (name == "n_components" and plan.validate_clusters) or (name == "order" and plan.validate_forecast):
            continue
        value = getattr(plan, name)
        if name == "task":
            value = values[value]
        elif isinstance(value, (list, tuple)):
            value = "、".join(map(str, value)) or ("等权" if name == "weights" else "未指定")
        captions.append(f"{label} = {value if value is not None else '未指定'}")
    captions.extend(option_captions(plan, include_defaults=True))
    if plan.validate_prediction:
        captions.append("验证模式 = 训练内交叉验证，独立留出检验")
        if plan.task == "classification":
            strengths = str(plan.comparison_logistic_c) if plan.comparison_logistic_c else "0.1 / 1 / 10"
            captions.append(f"候选参数 = Logistic C 取 {strengths}；随机森林 100 棵树，叶节点至少 4 条")
        else:
            captions.append("候选参数 = 岭回归 α 取 10 / 1 / 0.1，与随机森林比较")
        captions.append("有指定森林深度时使用指定值，否则按训练折样本量与叶节点下限设置深度。训练验证误差相近时优先简单模型。")
    if plan.validate_clusters:
        captions.append("验证模式 = 比较 2–6 簇；轮廓、最小簇规模和重抽样稳定性筛选")
    if plan.validate_forecast:
        captions.append("验证模式 = 末值、历史漂移、ARIMA(1,1,0)；按指定跨度滚动验证和末段留出")
    if plan.primary_term and plan.kind == "ordinal":
        captions.append(f"分界诊断与调整前后比较的主要解释项 = {plan.primary_term}")
    if plan.kind in SCALE_METHODS:
        captions.append(f"题项计分核实 = {'已确认' if plan.scale_confirmed else '运行前确认'}")
    return captions


def selection_limits(method, role):
    if method in SPECIAL and role in SPECIAL[method].fields:
        return SPECIAL[method].fields[role][1:3]
    if role == "outcome":
        return 1, 1
    if role == "group":
        return (0 if method in OPTIONAL_GROUP else 1), 1
    if role == "batch":
        return (1 if method in {"two_way_anova", "three_way_anova"} else 0), 1
    if role == "time":
        return (1 if method in {"kaplan_meier", "cox"} else 0), 1
    if role == "event":
        return 1, 1
    if role == "covariates":
        if method in SINGLE_COVARIATE:
            return 1, 1
        return (1 if method in {"ancova", "partial_corr"} else 0), None
    if role == "predictors":
        return (0 if method == "ordinal" else 1), (1 if method in SINGLE_PREDICTOR else None)
    if role == "variables":
        if method in SUMMARY_METHODS:
            return 1, None
        return {"viz_bubble": (1, 1), "cochran_q": (3, None), "ahp": (3, 10),
                "coordination": (2, 2), "apriori": (2, 20)}.get(method, (2, None))
    return (1 if role == "instruments" else 0), None


def variable_label(kind, role):
    if kind in SPECIAL and role in SPECIAL[kind].fields:
        return SPECIAL[kind].fields[role][0]
    names = {"outcome": "主要变量", "group": "分组变量", "batch": "批次", "predictors": "自变量",
             "covariates": "协变量", "variables": "分析变量", "time": "时间字段", "event": "事件（0 删失 / 1 事件）",
             "instruments": "工具变量", "costs": "成本型指标"}
    special = {
        "three_way_anova": {"group": "第一个因素", "batch": "第二个因素", "covariates": "第三个因素"},
        "two_way_anova": {"group": "第一个因素", "batch": "第二个因素"},
        "mediation": {"covariates": "中介变量"}, "moderation": {"covariates": "调节变量"},
        "viz_bubble": {"variables": "气泡大小"}, "viz_roc": {"predictors": "预测评分 / 概率"},
        "viz_scatter": {"outcome": "纵轴 Y", "predictors": "横轴 X", "group": "着色分组"},
        "kappa": {"outcome": "第一次评定", "group": "第二次评定"},
        "mcnemar": {"outcome": "第一次测量", "group": "第二次测量"},
    }
    if kind in XY_METHODS:
        names.update({"outcome": "纵轴 Y", "predictors": "横轴 X", "group": "着色分组"})
        if kind == "viz_bubble" and role == "variables":
            return "气泡大小"
        return names[role]
    if role == "group" and kind in PAIRED_METHODS:
        return "测量条件"
    return special.get(kind, {}).get(role, names[role])


def required_sample_type(kind):
    if kind in PAIRED_METHODS:
        return "paired"
    if kind in INDEPENDENT_METHODS or kind.startswith("ml_"):
        return "independent"
    return "unknown"


def design_hint(kind):
    if kind in PAIRED_METHODS:
        return "必需研究设计：配对 / 重复测量。运行时需指定对象标识。"
    if kind in PAIRED_COLUMNS:
        return "必需研究设计：确认样本结构。每行代表一名独立对象，配对测量分别放在不同列。"
    if kind in INDEPENDENT_METHODS or kind.startswith("ml_"):
        return "必需研究设计：独立样本。请在数据集的「预览保存」中确认。"
    return ""


def validate_manual_inputs(plan, frame):
    kind = plan.kind
    roles = set(METHODS[kind].roles)
    widgets = ("group", "batch", "predictors", "covariates", "variables", "time", "event", "instruments", "costs")
    fields = []
    for role in ("outcome", *widgets):
        if role == "outcome":
            if not needs_outcome(kind, plan.variables):
                continue
        elif role not in roles:
            continue
        values = getattr(plan, "cost_variables" if role == "costs" else role)
        columns = [values] if isinstance(values, str) else (values or [])
        if role == "variables" and kind in SUMMARY_METHODS and not columns and plan.outcome:
            continue
        minimum, maximum = selection_limits(kind, role)
        label = variable_label(kind, role)
        if minimum == maximum and len(columns) != minimum:
            raise ValueError(f"「{label}」需要选择 {minimum} 项。")
        if len(columns) < minimum or (maximum is not None and len(columns) > maximum):
            count = f"{minimum}–{maximum}" if maximum is not None else f"至少 {minimum}"
            raise ValueError(f"「{label}」需要选择{count}项。")
        if role != "costs":
            fields.extend(columns)
    if len(fields) != len(set(fields)):
        raise ValueError("请为不同的变量角色选择不同字段。")
    if plan.subject and plan.subject in fields:
        raise ValueError("对象标识须使用独立字段。")
    if not set(plan.cost_variables) <= set(plan.variables):
        raise ValueError("成本型指标必须来自已选分析变量。")
    if kind == "iv2sls" and len(plan.instruments) < len(plan.predictors):
        raise ValueError("工具变量数量须不少于内生解释变量数量。")
    if "positive" in roles and not plan.positive_class:
        raise ValueError("请选择目标事件类别。")
    if kind == "ordinal" and plan.outcome in frame:
        if not (plan.predictors or plan.covariates):
            raise ValueError("请至少选择一个自变量或协变量。")
        levels = set(frame[plan.outcome].dropna().astype(str))
        if set(plan.category_order) != levels or len(plan.category_order) != len(levels):
            raise ValueError("请填写完整、不重复的从低到高类别顺序。")
    if kind == "rwg" and plan.test_value < 2:
        raise ValueError("请输入量尺的实际类别数，至少为 2。")
    if plan.weights and (len(plan.weights) != len(plan.variables)
                         or any(not isfinite(value) or value < 0 for value in plan.weights)
                         or sum(plan.weights) <= 0):
        raise ValueError("权重需与已选指标等长，均为非负数且总和大于零。")
    if "order" in roles and not all(0 <= value <= 5 for value in plan.order):
        raise ValueError("ARIMA 阶数 p、d、q 须为 0–5 的整数。")
    if kind == "pls" and plan.n_components > len(plan.predictors):
        raise ValueError("PLS 成分数不能超过自变量数量。")
    if kind == "pca" and plan.n_components > len(plan.variables):
        raise ValueError("主成分数不能超过已选变量数量。")
    if kind in {"efa", "factor_analysis"} and plan.n_components >= len(plan.variables):
        raise ValueError("因子数须少于已选变量数量。")
