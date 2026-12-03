"""Executable method catalog shared by the desktop, agent schema and reports."""
from dataclasses import dataclass
from .special_catalog import SPECIAL, SPECIAL_CATEGORIES

CATEGORIES = ("通用方法", "问卷研究", "可视化", "进阶方法", "实验/医学研究", "综合评价", "计量经济研究", "机器学习") + SPECIAL_CATEGORIES

@dataclass(frozen=True)
class Method:
    key: str
    label: str
    category: str
    roles: tuple[str, ...]
    help: str

METHODS = {}
def add(category, roles, help, entries):
    for key, label in entries:
        METHODS[key] = Method(key, label, category, tuple(roles.split()), help)

add(CATEGORIES[0], "variables group", "选择需要汇总的字段；按所选方法处理数值或类别。", [("frequency","频数"),("classified_summary","分类汇总"),("descriptive","描述")])
add(CATEGORIES[0], "group", "选择两个类别字段，检查独立观测与期望频数。", [("crosstab","交叉（卡方）")])
add(CATEGORIES[0], "predictors corr", "主要变量为 Y，自变量选择一个数值 X。", [("correlation","相关")])
add(CATEGORIES[0], "predictors covariates batch", "连续结果；至少一个数值自变量。类别调整变量放协变量。", [("regression","线性回归")])
add(CATEGORIES[0], "group", "数值结果与类别分组；先确认独立或配对设计。", [("anova","方差"),("independent_t","独立 t 检验"),("paired_t","配对 t 检验"),("nonparametric","非参数检验"),("levene","方差齐性检验"),("two_sample_ks","两样本 KS 检验"),("permutation","两样本置换检验")])
add(CATEGORIES[0], "reference", "数值结果与事先确定的参考值。", [("one_sample","单样本 t 检验"),("sign_test","符号检验")])
add(CATEGORIES[0], "", "数值结果；正态性检验需结合图形而非只看 p 值。", [("normality","正态性检验")])
add(CATEGORIES[1], "variables scale", "选择同一构念的数值题项，先处理反向计分与特殊缺失。", [("reliability","信度"),("item_analysis","项目分析"),("harman","共同方法偏差（Harman 单因子）"),("rwg","rwg 组内一致性")])
add(CATEGORIES[1], "variables components", "数值题项；EFA 与主成分不同，因子数需研究者确认。", [("factor_analysis","效度（探索性因子）")])
add(CATEGORIES[1], "variables", "多选题请先拆为 0/1 列；NPS 选择 0–10 的推荐评分。", [("multiple_response","多选题"),("nps","NPS")])
add(CATEGORIES[1], "group", "两个类别字段，按列联表进行对应分析。", [("correspondence","对应分析")])
add(CATEGORIES[1], "predictors covariates bootstrap", "数值 X、Y；中介/调节变量仅选择一个协变量。观察性关联不能证明因果。", [("mediation","中介作用"),("moderation","调节作用")])
add(CATEGORIES[1], "predictors corr", "主要变量与一个数值复测字段，相关不等于一致性。", [("retest","重测信度")])
add(CATEGORIES[2], "variables group predictors positive", "按所选图形提供数值列、类别列或 X；图形不自动产生推断结论。", [("viz_scatter","散点图"),("viz_hist","直方图"),("viz_box","箱线图"),("viz_wordcloud","词云"),("viz_error","误差线图"),("viz_qq","P-P / Q-Q 图"),("viz_roc","ROC 曲线"),("viz_quadrant","象限图"),("viz_pie","饼图"),("viz_pareto","帕累托图"),("viz_line","簇状图（折线）"),("viz_bubble","气泡图"),("viz_kde","核密度图"),("viz_violin","小提琴图"),("viz_heatmap","热力图"),("viz_forest","森林图（描述均值区间）"),("viz_radar","雷达图")])
add(CATEGORIES[3], "variables components", "多列数值，聚类前标准化；簇数或成分数由使用者确定。", [("kmeans","聚类（K-means）"),("hierarchical","分层聚类"),("pca","主成分"),("efa","探索性因子"),("dbscan","DBSCAN 聚类")])
add(CATEGORIES[3], "predictors quantile penalty", "数值结果和数值自变量；正则化参数固定，系数不是显著性检验。", [("quantile","分位数回归"),("ridge","岭回归"),("lasso","Lasso 回归"),("pls","PLS 回归"),("curve","曲线回归（二次项）")])
add(CATEGORIES[3], "predictors positive", "结果为分类字段，自变量为数值；有序 Logit 需填写从低到高的类别顺序。", [("multinomial","多分类 Logit"),("ordinal","有序 Logit")])
add(CATEGORIES[3], "group batch covariates", "类别因素填分组与批次，三因素在协变量中选第三个类别字段；使用 II 型平方和。", [("two_way_anova","双因素方差"),("three_way_anova","三因素方差"),("ancova","协方差")])
add(CATEGORIES[3], "group", "数值结果与独立类别分组；Tukey 假定方差相近。", [("tukey","事后多重比较")])
add(CATEGORIES[3], "predictors covariates", "选择一个 X 与数值控制变量，计算残差之间的相关。", [("partial_corr","偏相关")])
add(CATEGORIES[4], "group", "两个类别字段；配对卡方与 Kappa 使用同一受试者的两次分类（每行一对）。", [("medical_chi","卡方检验"),("kappa","Kappa"),("mcnemar","配对卡方"),("fisher","Fisher 卡方"),("odds_ratio","OR 值"),("cochran_q","Cochran's Q 检验")])
add(CATEGORIES[4], "predictors positive", "数值自变量；计数回归需非负整数结果，二元模型需确认事件类别。", [("logistic","二元 Logit"),("probit","二元 Probit"),("poisson","Poisson 回归"),("negative_binomial","负二项回归")])
add(CATEGORIES[4], "group", "长表格式：数值结果、测量条件、受试者 ID；要求完整配对。", [("wilcoxon","配对样本 Wilcoxon"),("friedman","多样本 Friedman"),("repeated_anova","重复测量方差")])
add(CATEGORIES[4], "reference", "数值结果与预先指定的参考值。", [("one_wilcoxon","单样本 Wilcoxon")])
add(CATEGORIES[4], "variables", "每行为受试者，每列为评定者或条件；ICC 提供双向随机单次绝对一致性 ICC(2,1)。", [("icc","ICC 组内相关系数"),("cochran_q","Cochran's Q 检验")])
add(CATEGORIES[4], "predictors", "结果与一个数值测量字段，按配对差异绘制一致性界限。", [("bland_altman","Bland–Altman")])
add(CATEGORIES[4], "time event predictors", "时间列必须非负；事件列为 0/1（1=事件，0=右删失）；独立受试者。", [("kaplan_meier","Kaplan–Meier"),("cox","Cox 回归")])
add(CATEGORIES[4], "", "按当前行顺序检验游程；不可随意重排观测。", [("runs","游程检验")])
add(CATEGORIES[5], "variables costs weights", "每行为评价对象，每列为数值指标。指定成本型指标；默认其余为效益型。", [("entropy","熵值法"),("critic","CRITIC 权重"),("cv_weight","独立性权重（变异系数）"),("topsis","TOPSIS"),("entropy_topsis","熵权 TOPSIS"),("grey_relation","灰色关联法"),("weighted_index","综合指数"),("wsr","WSR 秩和比"),("vikor","VIKOR"),("obstacle","障碍度"),("coordination","耦合协调度"),("mds","多维尺度 MDS"),("ahp","AHP 层次分析")])
add(CATEGORIES[6], "predictors", "数值结果和数值自变量；稳健回归采用 Huber M 估计。", [("ols","OLS 回归"),("robust","Robust 回归"),("heteroscedasticity","异质性（异方差）检验")])
add(CATEGORIES[6], "predictors instruments", "工具变量必须有理论依据；工具数量不少于内生解释变量数量。", [("iv2sls","两阶段回归 TSLS")])
add(CATEGORIES[6], "time forecast order season", "按时间字段排序，时间唯一、无缺失且等间隔；未选择时间字段时使用当前行序。", [("adf","ADF 检验"),("arima","ARIMA 预测"),("acf_pacf","偏（自）相关图"),("kpss","KPSS 平稳性检验"),("ljung_box","Ljung–Box 白噪声"),("seasonal","季节性分解"),("sarima","季节 SARIMA")])
add(CATEGORIES[6], "predictors time", "主要变量与一个数值序列，先核实趋势、平稳性和时间顺序；格兰杰不代表因果。", [("granger","格兰杰检验"),("cointegration","coint 协整")])
add(CATEGORIES[6], "", "非负数值结果，零值保留；用于描述分配差异。", [("gini","Gini 基尼系数"),("theil","泰尔指数")])
add(CATEGORIES[7], "predictors task holdout penalty", "先划分训练/测试集，再在训练集拟合预处理；测试集仅评估。自变量为数值，不以训练准确率代替测试表现。", [("ml_tree","决策树"),("ml_forest","随机森林"),("ml_knn","KNN"),("ml_nb","朴素贝叶斯"),("ml_svm","支持向量机"),("ml_mlp","神经网络"),("ml_logistic","logistic 回归"),("ml_xgboost","XGBoost"),("ml_gbdt","GBDT"),("ml_adaboost","Adaboost"),("ml_extra","极端随机树"),("ml_catboost","CatBoost"),("ml_lightgbm","LightGBM")])
add(CATEGORIES[7], "variables support", "先将事务条目拆成 0/1 列；最多 20 个条目，枚举长度不超过 3 的频繁项集。", [("apriori","apriori 关联分析")])

for key, method in SPECIAL.items():
    roles = tuple(role for role in method.fields if role != "outcome")
    METHODS[key] = Method(key, method.label, method.category, roles, method.description)

LEGACY_LABELS = {"group_comparison":"组间比较", "factor_analysis":"探索性因子分析 EFA"}
for key, roles in {
    "frequency":"variables",
    "anova":"group covariates batch",
    "logistic":"predictors covariates batch positive",
    "nps":"",
    "two_way_anova":"group batch",
    "pls":"predictors components",
    "dbscan":"variables penalty",
    "kaplan_meier":"time event",
    "viz_scatter":"predictors group", "viz_hist":"group", "viz_box":"group", "viz_wordcloud":"", "viz_error":"group",
    "viz_qq":"", "viz_roc":"predictors positive", "viz_quadrant":"predictors group", "viz_pie":"", "viz_pareto":"",
    "viz_line":"predictors group", "viz_bubble":"predictors variables group", "viz_kde":"", "viz_violin":"group",
    "viz_heatmap":"variables", "viz_forest":"variables", "viz_radar":"variables", "rwg":"variables scale reference",
    "mediation":"predictors covariates bootstrap", "moderation":"predictors covariates",
    "quantile":"predictors quantile", "ridge":"predictors penalty", "lasso":"predictors penalty", "curve":"predictors",
    "multinomial":"predictors", "ordinal":"predictors covariates order_categories",
    "poisson":"predictors", "negative_binomial":"predictors",
    "entropy":"variables costs", "critic":"variables costs", "cv_weight":"variables costs",
    "entropy_topsis":"variables costs", "wsr":"variables costs", "mds":"variables", "ahp":"variables",
    "adf":"time", "acf_pacf":"time", "kpss":"time", "ljung_box":"time lags", "granger":"predictors time lags",
    "arima":"time forecast order", "sarima":"time forecast order season", "seasonal":"time season",
    "permutation":"group bootstrap",
}.items():
    old=METHODS[key]; METHODS[key]=Method(key,old.label,old.category,tuple(roles.split()),old.help)
LABELS = {**LEGACY_LABELS, **{k:m.label for k,m in METHODS.items()}}
_cv=METHODS["cv_weight"]
METHODS["cv_weight"]=Method(_cv.key,"变异系数权重",_cv.category,_cv.roles,_cv.help)
LABELS["cv_weight"]="变异系数权重"
for key,help_text in {
    "frequency":"按变量分别统计频数与百分比。",
    "descriptive":"汇总数值分布。可选择一个或多个变量，并按类别分组。",
    "correlation":"选择一组变量计算 Pearson 线性相关或 Spearman 秩相关。",
    "viz_scatter":"选择数值横轴 X 和纵轴 Y。可选择一个类别字段，按颜色区分数据点。",
    "viz_hist":"选择数值变量。可按类别叠加直方图，各组使用相同的分箱边界。",
    "viz_line":"选择数值横轴 X 和纵轴 Y。可按类别分别排序并连线。",
    "viz_bubble":"选择数值横轴 X、纵轴 Y 和非负的气泡大小。可按类别着色。",
    "viz_quadrant":"选择数值横轴 X 和纵轴 Y。可按类别着色，象限基准按所有纳入点计算。",
    "anova":"比较独立组的均值。当前两组使用 Welch t，多组使用 Welch 方差；可按需调整协变量或批次。",
    "independent_t":"比较两个独立组的均值，采用 Welch t 检验。",
    "paired_t":"比较同一对象在两个条件下的均值。数据需为长表，每个对象每个条件一条记录。",
    "moderation":"对 X 与调节变量中心化后拟合交互项，报告模型系数与区间。",
    "mediation":"单一连续中介的线性关联模型，使用 bootstrap 估计间接效应区间。",
    "rwg":"每行一名评分者，题项使用同一量尺，输入类别数以计算均匀零分布下的方差。",
    "ordinal":"有序结果。可加入数值自变量或协变量，分类协变量以参考类别编码。须确认结果从低到高的顺序。",
    "multinomial":"用数值自变量拟合无序多分类 Logit，按类别排序自动确定参考类。",
    "arima":"按时间排序后进行 ARIMA 预测。留空使用当前行序，序列须完整且等间隔。",
    "sarima":"按时间排序后进行季节 ARIMA 预测。至少三个完整周期，季节阶数固定为 (1,0,0,s)。",
    "ahp":"选择判断矩阵的 3–10 列。矩阵须为方阵、对角值为 1，且成对元素互为倒数。",
    "mds":"基于标准化后的数值变量计算二维坐标，最多支持 1,000 个对象。",
    "probit":"选择二分类结果及目标事件类别，估计概率模型。",
    "poisson":"结果须为非负整数计数。采用 Poisson 回归。",
    "negative_binomial":"结果须为非负整数计数。采用负二项回归估计额外离散。",
    "bland_altman":"同一对象的两次测量分列填写，估计平均差及 95% 一致性界限。",
    "cochran_q":"每行为独立受试者，选择至少三个同一受试者的配对 0/1 条件列；两个条件使用配对卡方。",
    "viz_wordcloud":"选择文本结果列，按完整单元格文本的频数生成词云；不自动进行中文分词。",
    "kappa":"每行为同一受试者的一对评定，两列须使用相同类别编码；独立单位为受试者。",
    "mcnemar":"每行为同一受试者的一对二分类测量，两列须使用相同类别编码；独立单位为受试者。"
}.items():
    item=METHODS[key];METHODS[key]=Method(key,item.label,item.category,item.roles,help_text)
KEYS = tuple(LABELS)


def method_path(kind):
    if kind == "group_comparison":
        return f"{CATEGORIES[0]}_{LABELS[kind]}"
    method = METHODS[kind]
    return f"{method.category}_{method.label}"
