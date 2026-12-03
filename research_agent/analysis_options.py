"""Editable algorithm parameters shared by the form and the local engine."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Option:
    key: str
    label: str
    default: object
    description: str
    bounds: tuple = ()
    choices: tuple = ()
    nullable: bool = False
    text: bool = False

    def validate(self, value):
        if value is None and self.nullable:
            return
        if self.choices and any(type(value) is type(key) and value == key for key, _ in self.choices):
            return
        if self.text and isinstance(value, str) and len(value.strip()) <= 240 and "\n" not in value:
            return
        if self.bounds:
            valid_type = type(value) is int if type(self.bounds[0]) is int else type(value) in (float, int)
            if valid_type and isfinite(value) and self.bounds[0] <= value <= self.bounds[1]:
                return
        raise ValueError(f"「{self.label}」超出可用选项或范围。")


def choice(key, label, default, description, /, **values):
    return Option(key, label, default, description, choices=tuple(values.items()))


def toggle(key, label, default, description):
    return Option(key, label, default, description, choices=((False, "否"), (True, "是")))


def number(key, label, default, lower, upper, description, nullable=False):
    return Option(key, label, default, description, (lower, upper), nullable=nullable)


MISSING = choice("missing_rows", "缺失记录", "complete", "只检查该方法所用字段，非有限数值按缺失值处理。",
                 complete="按方法规则处理", require="有缺失时停止计算")
ALTERNATIVE = choice("alternative", "备择方向", "two-sided", "单侧检验应在看结果前指定；差值方向由方法输出说明。",
                     **{"two-sided": "双侧", "less": "小于", "greater": "大于"})
MULTIPLE = choice("adjustment", "两两比较 p 值校正", "holm", "在同一步的全部组对内校正 p 值。",
                  holm="Holm", bonferroni="Bonferroni", fdr_bh="Benjamini–Hochberg")
COV = choice("covariance", "协方差估计", "HC3", "影响回归系数的标准误、检验及区间；仅调整线性模型时使用。",
             HC3="HC3 稳健", HC1="HC1 稳健", HC0="HC0 稳健", nonrobust="经典同方差")
ROTATION = Option("rotation", "因子旋转", "varimax", "按选定方式旋转载荷，影响载荷的解释。",
                  choices=(("varimax", "方差最大旋转"), ("quartimax", "四次方最大旋转"), (None, "不旋转")))
ITERATIONS = number("max_iter", "最大迭代次数", 500, 20, 20000, "模型求解允许的迭代上限。")
TOL = number("tolerance", "收敛容差", .0001, .00000001, .1, "控制迭代停止的精度。")
LEARNING_RATE = number("learning_rate", "学习率", .1, .0001, 1., "缩放每次提升或更新的幅度。")
N_TREES = number("n_estimators", "决策树数量", 150, 1, 1500, "集成训练的基学习器数量。")
POINTS = number("plot_rows", "最多绘图行数", 5000, 10, 5000, "从有效数据按行顺序取前若干行绘图。")
POST_HOC = toggle("post_hoc", "附加两两比较", False, "总体检验后列出各对条件的检验及多重比较校正。")
INDEX_INTERVAL = number("interval_reps", "重抽样次数", 0, 0, 2000, "0 仅给点估计；200–2,000 次给独立记录的百分位 bootstrap 区间。")
RANK_TIES = choice("ranking_ties", "并列名次", "min", "按得分降序，对相同得分指定名次。",
                   min="最前共同名次", max="最后共同名次", dense="连续共同名次")
BINS = number("bins", "直方图箱数", None, 2, 200, "留空由程序根据数据自动确定箱数。", nullable=True)
WILCOXON = choice("zero_method", "零差值处理", "wilcox", "控制差值为零的配对如何计入秩。",
                  wilcox="排除零差值", pratt="秩中纳入零差值", zsplit="零差值秩均分")
FREQUENCY = (
    toggle("include_missing", "单列缺失类别", True, "缺失仍计入总百分比分母。关闭仅隐藏该行。"),
    choice("frequency_order", "类别顺序", "count", "改变频数表及图表中的类别顺序。", count="频数降序", label="标签升序"),
)
DESCRIBE = (toggle("quartiles", "显示四分位数", True, "显示第 25 与第 75 百分位。"),)
SPEARMAN = number("spearman_reps", "Spearman 区间重抽样次数", 1000, 200, 3000, "仅对 Spearman 且成对样本不超过 5,000 时生效。")
ANOVA = choice("sum_squares", "平方和类型", "2", "不平衡设计中类型会影响推断；III 型使用和为零对比，并不检验相同假设。",
               **{"2": "II 型", "3": "III 型"})
METHOD_OPTIONS = {
    "frequency": FREQUENCY, "descriptive": DESCRIBE,
    "classified_summary": (toggle("quartiles", "附加四分位数", False, "在分组表增加第 25 与第 75 百分位。"),),
    "correlation": (SPEARMAN,), "retest": (SPEARMAN,),
    "group_comparison": (MULTIPLE, COV), "anova": (MULTIPLE, COV),
    "independent_t": (ALTERNATIVE, toggle("equal_variance", "假定两组方差相同", False, "默认使用 Welch；确认方差相同后可切换合并方差 t 检验。")),
    "paired_t": (ALTERNATIVE,),
    "regression": (COV,), "ols": (COV,),
    "crosstab": (toggle("yates", "2×2 连续性校正", False, "只对自由度为 1 的卡方检验生效。"),),
    "fisher": (ALTERNATIVE,),
    "odds_ratio": (choice("or_interval", "OR 区间", "normal", "根据对数 OR 的标准误构造区间。", normal="样本 OR / Wald 正态区间", conditional="条件 OR / 精确区间"),),
    "nonparametric": (MULTIPLE, toggle("pairwise", "生成两两比较", True, "三组及以上时，在总体 Kruskal–Wallis 检验后列出各组对结果。")),
    "levene": (choice("center", "组内中心", "median", "依据组均值、中位数或截尾均值计算离差。",
                      median="中位数", mean="均值", trimmed="截尾均值"),),
    "two_sample_ks": (ALTERNATIVE, choice("ks_method", "p 值方法", "auto", "精确模式依赖连续分布假设，含并列值时需谨慎解释。",
                      auto="自动", exact="精确", asymp="渐近")),
    "one_sample": (ALTERNATIVE,), "sign_test": (ALTERNATIVE,), "one_wilcoxon": (ALTERNATIVE, WILCOXON),
    "wilcoxon": (ALTERNATIVE, WILCOXON), "permutation": (ALTERNATIVE,),
    "normality": (toggle("dagostino", "补充 D’Agostino–Pearson", False, "至少 8 条有效观测，联合偏度和峰度检验。"),),
    "reliability": (toggle("standardized_alpha", "附加标准化 α", False, "基于标准化后的题项另算 Cronbach α。"),),
    "item_analysis": (choice("item_correlation", "校正题总相关", "pearson", "每个题项与其余题项总分的关联度量。",
                             pearson="Pearson", spearman="Spearman"),),
    "harman": (toggle("scale_items", "标准化题项", True, "标准化后基于相关结构；关闭则保留原始方差权重。"),),
    "rwg": (number("null_variance", "零分布方差", None, .001, 100000., "留空使用量尺类别均匀分布的理论方差。", nullable=True),),
    "multiple_response": (toggle("respondents_only", "个案分母仅含作答者", False, "以至少选中一个选项的记录为个案分母。"),),
    "nps": (INDEX_INTERVAL,), "gini": (INDEX_INTERVAL,), "theil": (INDEX_INTERVAL,),
    "correspondence": (number("dimensions", "坐标维数上限", 2, 1, 20, "实际输出受行列类别数限制。"),),
    "tukey": (choice("variance_mode", "方差假设", "equal", "选择组间事后比较模型。",
                     equal="等方差 Tukey HSD", unequal="异方差 Games–Howell"),),
    "mediation": (choice("mediation_interval", "间接效应区间", "percentile", "选择 bootstrap 区间构造方法。",
                         percentile="百分位区间", basic="基本区间"),),
    "partial_corr": (ALTERNATIVE,),
    "pca": (toggle("whiten", "白化成分得分", False, "使输出的各个主成分得分达到单位样本方差。"),),
    "factor_analysis": (ROTATION, number("max_iter", "最大迭代次数", 2000, 20, 20000, ITERATIONS.description)),
    "kmeans": (number("n_init", "独立初始化次数", 10, 1, 100, "返回惯量最小的一次。"), number("max_iter", "最大迭代次数", 300, 20, 20000, ITERATIONS.description), TOL),
    "hierarchical": (choice("linkage", "簇间距离", "ward", "Ward 最小化簇内方差，其余策略使用欧氏距离。",
                           ward="Ward", complete="最大距离", average="平均距离", single="最小距离"),),
    "dbscan": (number("min_samples", "核心点最少样本", 5, 2, 1000, "邻域内最少观测数，包含该点。"),
               choice("metric", "邻域距离", "euclidean", "在标准化空间内度量距离。", euclidean="欧氏", manhattan="曼哈顿")),
    "ridge": (choice("ridge_solver", "岭回归求解器", "auto", "默认由算法选择；LSQR 使用下方收敛容差。", auto="自动", svd="奇异值分解", lsqr="迭代最小二乘"), TOL), "lasso": (number("max_iter", "最大迭代次数", 20000, 20, 50000, ITERATIONS.description), TOL),
    "pls": (ITERATIONS, number("tolerance", "收敛容差", .000001, .00000001, .1, TOL.description)),
    "quantile": (number("max_iter", "最大迭代次数", 5000, 20, 20000, ITERATIONS.description),
                 choice("quantile_cov", "区间估计", "robust", "正态近似区间的协方差估计法。",
                        robust="异方差稳健", iid="同方差独立")),
    "robust": (number("huber_t", "Huber 阈值", 1.345, .1, 5., "以稳健尺度为单位，较小值更早降低极端残差的权重。"),),
    "logistic": (number("max_iter", "最大迭代次数", 200, 20, 20000, ITERATIONS.description),),
    "ordinal": (ITERATIONS, choice("ordinal_link", "链接函数", "logit", "有序模型的潜在误差分布。",
                  logit="Logit（逻辑斯蒂）", probit="Probit（正态）")),
    "multinomial": (ITERATIONS,), "probit": (ITERATIONS,), "poisson": (ITERATIONS,), "negative_binomial": (ITERATIONS,),
    "curve": (COV,), "moderation": (COV,),
    "two_way_anova": (ANOVA,), "three_way_anova": (ANOVA,), "ancova": (ANOVA,),
    "mcnemar": (choice("mcnemar_p", "p 值方法", "exact", "样本不大时优先使用精确二项检验。",
                       exact="精确二项", corrected="连续性校正卡方", asymptotic="未校正卡方"),),
    "cochran_q": (POST_HOC, MULTIPLE), "friedman": (POST_HOC, MULTIPLE),
    "kappa": (toggle("agreement_details", "报告观察与预期一致率", False, "补充机会校正前的对角线一致率及随机期望。"),),
    "icc": (choice("icc_type", "一致性模型", "ICC(2,1)", "依据评定者是否固定、以及是否要排除评分者系统差异选择。",
                   **{"ICC(2,1)": "ICC(2,1) 绝对一致性", "ICC(3,1)": "ICC(3,1) 一致性"}),),
    "repeated_anova": (toggle("sphericity", "补充 Greenhouse–Geisser 校正", False, "至少三个条件时，修正重复测量 F 检验的自由度。"),),
    "iv2sls": (toggle("first_stage", "报告第一阶段工具变量检验", False, "每个内生解释变量对工具变量的联合 F 检验，仅作相关性诊断。"),),
    "kaplan_meier": (toggle("survival_ci", "附加生存率区间", False, "根据 Greenwood 标准误计算点态正态近似区间。"),
                    number("confidence_level", "置信水平", .95, .8, .999, "仅在开启生存率区间时使用。")),
    "bland_altman": (number("loa_level", "一致性界限覆盖率", .95, .8, .999, "以差值正态近似计算界限；与界限本身的置信区间不同。"),),
    "runs": (choice("cutoff", "二分切点", "median", "将有序观测分为切点上、下两组。", median="中位数", mean="均值"),),
    "cox": (choice("ties", "并列事件时间", "breslow", "部分似然中同时发生事件的近似处理。", breslow="Breslow", efron="Efron"),),
    "ahp": (number("cr_limit", "一致性提醒阈值", .1, .01, .3, "CR 达到此值时提示重新核对判断矩阵。"),),
    "grey_relation": (number("resolution", "区分系数 ρ", .5, .01, 1., "调节灰色关联系数对偏差的敏感度。"),),
    "vikor": (number("v", "群体效益权重 v", .5, 0., 1., "个体最大遗憾对应权重 1−v。"),),
    "topsis": (choice("distance", "理想解距离", "euclidean", "计算对象到正负理想解的距离。",
                      euclidean="欧氏", manhattan="曼哈顿"),),
    "critic": (choice("criterion_correlation", "指标关联度量", "pearson", "根据指标相关性计算冲突性和权重。",
                       pearson="Pearson", spearman="Spearman"),),
    "mds": (number("dimensions", "输出维数", 2, 1, 6, "生成低维坐标，用于展示对象距离。"),
            number("n_init", "独立初始化次数", 2, 1, 20, "返回应力最小的一次。")),
    "adf": (choice("trend", "确定性项", "c", "选择单位根检验方程中的截距与趋势。", n="无", c="常数", ct="常数与线性趋势", ctt="常数与二次趋势"),
            choice("autolag", "滞后选择", "AIC", "比较不同滞后阶数的候选方程。", AIC="AIC", BIC="BIC", **{"t-stat": "末项 t 检验"})),
    "kpss": (choice("trend", "平稳性原假设", "c", "选择围绕常数或确定性线性趋势平稳。", c="水平平稳", ct="趋势平稳"),),
    "ljung_box": (number("model_df", "模型消耗自由度", 0, 0, 12, "检验拟合残差时，可按模型阶数调整；须小于有效最大滞后。"),),
    "granger": (choice("granger_test", "报告检验量", "F", "在各滞后阶下比较有无该解释序列的嵌套模型。",
                       F="残差平方和 F 检验", chi2="残差平方和卡方检验"),),
    "heteroscedasticity": (toggle("koenker", "使用 Koenker 稳健版本", True, "关闭则使用要求误差正态的原始 Breusch–Pagan 检验。"),),
    "acf_pacf": (number("max_lag", "最大展示滞后", 30, 1, 100, "实际阶数还受样本数限制。"),
                 choice("pacf_method", "PACF 估计", "ywadjusted", "指定偏自相关的估计公式。", ywadjusted="调整的 Yule–Walker", ywmle="未调整的 Yule–Walker", burg="Burg", ols="最小二乘")),
    "arima": (number("max_iter", "最大迭代次数", 300, 20, 3000, ITERATIONS.description),
              choice("trend", "确定性项", "n", "模型中的额外确定性项。", n="无", c="常数", t="线性趋势", ct="常数和线性趋势")),
    "seasonal": (choice("seasonal_model", "分解模型", "additive", "乘法模型要求原序列严格为正。", additive="加法", multiplicative="乘法"),),
    "cointegration": (choice("trend", "协整方程确定性项", "c", "控制协整回归中的截距和趋势项。", n="无", c="常数", ct="常数与线性趋势"),
                      choice("autolag", "滞后选择", "aic", "选择残差单位根检验的滞后阶数。", aic="AIC", bic="BIC")),
    "apriori": (number("max_itemset", "项集最大长度", 3, 1, 4, "枚举达到最小支持度的项集，长度越大计算量越高。"),
                number("min_confidence", "规则最小置信度", 0., 0., 1., "仅保留达到此阈值的方向性规则。")),
    "viz_hist": (BINS, toggle("density", "纵轴使用概率密度", False, "开启后各柱面积合计为 1。")),
    "viz_kde": (number("bandwidth", "带宽倍率", 1., .1, 5., "乘以默认带宽，越大越平滑。"),),
    "viz_violin": (number("bandwidth", "带宽倍率", 1., .1, 5., "乘以 Scott 带宽，越大越平滑。"),),
    "viz_box": (number("whisker", "箱须 IQR 倍数", 1.5, .1, 5., "超出箱体指定倍数四分位距的点单独绘制。"),
                toggle("show_fliers", "显示离群点", True, "只改变标记显示。")),
    "viz_heatmap": (choice("matrix_correlation", "关联度量", "pearson", "计算矩阵中每对变量的相关。",
                           pearson="Pearson", spearman="Spearman", kendall="Kendall"),),
    "viz_wordcloud": (number("max_words", "最大词条数", 200, 10, 500, "按完整单元格文字的频数取前若干条。"),),
    "viz_scatter": (number("point_size", "标记面积", 20, 2, 150, "以平方点计。"),),
    "viz_bubble": (number("bubble_scale", "气泡面积倍率", 250, 20, 500, "按最大气泡值相对缩放面积。"),),
    "viz_line": (number("line_width", "线宽", 1.5, .3, 5., "以点计。"),),
    "viz_pie": (number("start_angle", "起始角度", 0, 0, 359, "第一块饼片的起始角度。"),),
    "viz_qq": (choice("qq_plot", "图形类型", "both", "指定输出 P-P、Q-Q 或同时绘制。", both="P-P 与 Q-Q", qq="Q-Q", pp="P-P"),),
    "viz_quadrant": (choice("quadrant_center", "参考线位置", "mean", "分别按 X 与 Y 的选定中心绘制参考线。",
                            mean="均值", median="中位数"),),
    "ml_knn": (number("n_neighbors", "邻居数 K", None, 1, 200, "留空取 5 或训练集样本数中的较小者。", nullable=True),
               choice("weights", "邻居权重", "uniform", "确定近邻对预测的贡献。", uniform="等权", distance="按距离倒数")),
    "ml_nb": (number("var_smoothing", "方差平滑量比例", 1e-9, 1e-12, .01, "相对于最大特征方差的平滑比例。"),),
    "ml_svm": (choice("kernel", "核函数", "rbf", "核函数定义特征空间的相似度。", rbf="径向基", linear="线性", poly="多项式", sigmoid="Sigmoid"),
               choice("gamma", "核系数规则", "scale", "适用于径向基、多项式和 Sigmoid 核。", scale="按特征方差", auto="按特征个数"),
               number("degree", "多项式阶数", 3, 1, 6, "仅多项式核生效。")),
    "ml_mlp": (number("first_layer", "第一隐层宽度", 32, 1, 256, "第一隐藏层的神经元数。"),
               number("second_layer", "第二隐层宽度", 16, 0, 256, "0 表示使用单隐藏层。"),
               number("max_iter", "最大迭代次数", 600, 20, 5000, ITERATIONS.description),
               choice("activation", "激活函数", "relu", "隐藏层神经元的非线性激活。", relu="ReLU", tanh="Tanh", logistic="Sigmoid"),
               number("learning_rate_init", "初始学习率", .001, .00001, .5, LEARNING_RATE.description)),
    "ml_logistic": (number("max_iter", "最大迭代次数", 1000, 20, 10000, ITERATIONS.description), TOL),
    "ml_gbdt": (number("max_depth", "树最大深度", 3, 1, 25, "限制每棵基学习树的深度。"), LEARNING_RATE,
                number("subsample", "每轮训练抽样比例", 1., .1, 1., "降低比例可生成随机梯度提升。")),
    "ml_adaboost": (number("learning_rate", "学习率", 1., .0001, 1., LEARNING_RATE.description),),
    "ml_xgboost": (number("max_depth", "树最大深度", 4, 1, 25, "限制单树深度。"),
                   number("learning_rate", "学习率", .3, .0001, 1., LEARNING_RATE.description),
                   number("subsample", "每轮样本比例", 1., .1, 1., "控制每轮抽取的训练样本量。"),
                   number("colsample_bytree", "每棵树特征比例", 1., .1, 1., "控制每棵树可使用的特征比例。")),
    "ml_catboost": (number("depth", "树最大深度", 4, 1, 12, "限制 CatBoost 对称树的深度。"),
                    number("learning_rate", "学习率", None, .0001, 1., "留空使用 CatBoost 自动值。", nullable=True)),
    "ml_lightgbm": (number("num_leaves", "单树最大叶子数", 15, 2, 255, "限制单树复杂度。"), LEARNING_RATE,
                    number("min_child_samples", "叶节点最小样本量", 20, 1, 500, "过小的叶节点将不被拆分。")),
}
METHOD_OPTIONS["medical_chi"] = METHOD_OPTIONS["crosstab"]
METHOD_OPTIONS["entropy_topsis"] = METHOD_OPTIONS["topsis"]
METHOD_OPTIONS["efa"] = METHOD_OPTIONS["factor_analysis"]
METHOD_OPTIONS["sarima"] = (*METHOD_OPTIONS["arima"], *(
    number(f"seasonal_{key}", f"季节阶数 {key.upper()}", default, 0, 3, "季节 ARIMA 阶数。")
    for key, default in (("p", 1), ("d", 0), ("q", 0))))


def method_options(kind, task="classification"):
    from .special_catalog import SPECIAL
    if kind in SPECIAL:
        from .special_options import SPECIAL_OPTIONS
        return (*SPECIAL_OPTIONS.get(kind, ()), MISSING)
    if kind in {"ml_tree", "ml_forest", "ml_extra"}:
        ensemble = kind != "ml_tree"
        classification = task == "classification"
        criterion = ({"gini": "基尼不纯度", "entropy": "信息熵", "log_loss": "对数损失"} if classification
                     else {"squared_error": "平方误差", "absolute_error": "绝对误差", "friedman_mse": "Friedman 均方误差"})
        mode = "sqrt" if ensemble and classification else "all"
        trees = (
            choice("criterion", "节点分裂标准", next(iter(criterion)), "评估各候选拆分对纯度或误差的改善。", **criterion),
            choice("feature_rule", "最大特征数限制", mode, "每次拆分评估的候选特征量；数量模式填写下方数值。",
                   all="全部特征", sqrt="特征数的平方根", log2="特征数的以 2 为底对数", count="指定数量"),
            number("max_features", "候选特征数量", None, 1, 10000, "选择「指定数量」后必填，不大于已选特征数。", nullable=True),
            number("min_samples_split", "节点分裂最小样本量", 2, 2, 100000, "达到此数量才尝试拆分节点。"),
            number("min_samples_leaf", "叶节点最小样本量", 2 if ensemble else 3, 1, 100000, "每个新叶节点至少保留的训练样本数。"),
            number("max_depth", "树最大深度", None if ensemble else 6, 1, 100, "留空时由叶节点和拆分条件决定深度。", nullable=True),
        )
        if ensemble:
            trees += (N_TREES, toggle("bootstrap", "有放回采样", kind == "ml_forest", "每棵树独立有放回抽样训练。"),
                      toggle("oob_score", "袋外数据测试", False, "仅开启有放回采样时可用；袋外指标与独立测试集指标分开。"))
        return trees + (MISSING,)
    options = METHOD_OPTIONS.get(kind, ())
    if kind in {"entropy", "critic", "cv_weight", "topsis", "entropy_topsis", "grey_relation", "weighted_index", "wsr",
                "vikor", "obstacle", "coordination"}:
        options = (*options, RANK_TIES)
    if kind.startswith("viz_"):
        options = (*options, POINTS)
    if kind in {"ml_gbdt", "ml_adaboost", "ml_xgboost", "ml_catboost", "ml_lightgbm"}:
        options = (number("n_estimators", "提升迭代次数", 100, 1, 1500, N_TREES.description), *options)
    return (*options, MISSING)


def validate_options(kind, task, settings, feature_count):
    options = {spec.key: spec for spec in method_options(kind, task)}
    for key, value in settings.items():
        if key not in options:
            raise ValueError(f"该分析方法不支持参数 {key}。")
        options[key].validate(value)
    if settings.get("oob_score") and not settings.get("bootstrap", kind == "ml_forest"):
        raise ValueError("启用袋外数据测试前，请开启有放回采样。")
    if settings.get("feature_rule") == "count":
        count = settings.get("max_features")
        if count is None or count > feature_count:
            raise ValueError("请填写候选特征数量，范围为 1 到已选特征数。")
    if 0 < settings.get("interval_reps", 0) < 200:
        raise ValueError("区间重抽样次数请填 0，或 200–2,000。")


def tree_parameters(plan):
    defaults = {spec.key: spec.default for spec in method_options(plan.kind, plan.task)}
    options = defaults | plan.options
    mode = options["feature_rule"]
    parameters = {key: options[key] for key in ("criterion", "min_samples_split", "min_samples_leaf", "max_depth")}
    parameters["max_features"] = {"all": None, "count": options["max_features"]}.get(mode, mode)
    if plan.kind != "ml_tree":
        parameters.update({key: options[key] for key in ("n_estimators", "bootstrap", "oob_score")})
        parameters["n_jobs"] = 1
    return parameters


def option_captions(plan, *, include_defaults=False):
    show_defaults = include_defaults or plan.kind in {"ml_forest", "ml_extra", "ml_tree"}
    captions = []
    for spec in method_options(plan.kind, plan.task):
        if spec.key not in plan.options and (not show_defaults or (spec.key == MISSING.key and not include_defaults)):
            continue
        if spec.key == "max_features" and plan.options.get("feature_rule") != "count":
            continue
        value = plan.options.get(spec.key, spec.default)
        label = next((label for key, label in spec.choices if key == value), None)
        captions.append(f"{spec.label} = {label or ('自动 / 不限制' if value is None else value)}")
    return captions
