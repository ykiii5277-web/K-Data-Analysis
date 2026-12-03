"""Field contracts for study-level, design and specialist procedures."""
from dataclasses import dataclass


SPECIAL_CATEGORIES = ("Meta荟萃分析", "Power功效分析", "金融研究", "贝叶斯推断",
                      "潜变量分析", "GLMM与混合建模", "质量控制")


@dataclass(frozen=True)
class Specialist:
    category: str
    label: str
    description: str
    fields: dict


SPECIAL = {}


def add(key, category, label, description, **fields):
    SPECIAL[key] = Specialist(SPECIAL_CATEGORIES[category], label, description, fields)


def field(label, minimum=1, maximum=1, kind="numeric"):
    return label, minimum, maximum, kind


STUDY = field("研究标签 · 每项研究唯一", 0, 1, "label")
for key, label, input_order in (
    ("meta_continuous", "连续性", "试验组 n、均值、SD、对照组 n、均值、SD"),
    ("meta_binary", "二分类", "试验组事件数、试验组总数、对照组事件数、对照组总数"),
    ("meta_proportion", "单个率", "事件数、总数"),
    ("meta_mean", "平均值", "样本量、均值、标准差"),
    ("meta_corr", "相关系数", "Pearson r、样本量"),
    ("meta_ratio", "OR 和 HR 值", "OR 或 HR、对数标准误"),
    ("meta_p", "P 值合并", "各独立研究的 p 值"),
    ("meta_iv", "一般倒方差", "效应估计、标准误"),
):
    n_fields = len(input_order.split("、"))
    add(key, 0, label, f"每行一项独立研究。依次选择「{input_order}」。",
        variables=field(input_order, n_fields, n_fields), group=STUDY)

for key, label, description in (
    ("power_principles", "Power 原理", "画出样本量与功效关系，演示双侧独立组均值差的设计。"),
    ("power_mean", "均值差", "单组、配对差值或两独立组的 t 检验。输入标准化均值差。"),
    ("power_anova", "方差", "等比例单因素组间 F 检验，使用 Cohen f。"),
    ("power_ratio", "比率", "两独立组比例差的 Cohen h 正态近似。"),
    ("power_corr", "相关性", "用 Fisher z 近似计算 Pearson r 对零相关的功效。"),
    ("power_linear", "线性回归等", "用非中心 F 计算总体模型或增量 R² 的功效。"),
    ("power_glm", "广义模型", "二元暴露下的二项 Logistic 或等长观察窗的 Poisson Wald 近似。"),
):
    add(key, 1, label, description + "在更多参数中输入研究假设和样本量。")

TWO_RETURNS = field("资产收益率、基准收益率（小数）", 2, 2)
add("fin_event", 2, "事件研究法", "按时间顺序排列日收益率，用事件前市场模型估计正常收益。",
    variables=TWO_RETURNS, time=field("交易日期或序号", 0, 1, "time"))
add("fin_factor", 2, "因子模型回归", "用 HAC 标准误估计超额收益对共同风险因子的暴露。",
    outcome=field("资产超额收益率"), predictors=field("因子收益率", 1, 12))
add("fin_performance", 2, "绩效评价", "按周期收益率计算年化收益、波动、夏普、最大回撤以及可选的超额表现。",
    outcome=field("策略收益率（小数）"), predictors=field("基准收益率（小数）", 0, 1),
    time=field("交易日期或序号", 0, 1, "time"))
add("fin_portfolio", 2, "组合优化", "以历史收益估计协方差。支持只做多、权重和为 1 的最小方差及均值–方差组合。",
    variables=field("各资产同期收益率（小数）", 2, 30))
add("fin_returns", 2, "收益率计算", "按时间顺序将正值的复权价格转成简单或对数收益率。",
    variables=field("复权价格序列", 1, 30), time=field("交易日期或序号", 0, 1, "time"))
add("fin_risk", 2, "风险度量", "通过历史分位数或正态模型计算单期损失 VaR 与预期损失 ES。",
    outcome=field("收益率（小数）"))

PAIR = field("同一对象的两次数值测量", 2, 2)
BINARY = field("事件指示列（0/1）", 1, 1, "flag")
GROUP = field("分组变量", 1, 1, "category")
FACTORS = field("因素水平列", 1, 8, "label")
X = field("数值解释变量", 1, 12)
Y = field("连续结果")
add("bayes_prop", 3, "贝叶斯比例检验", "采用 Beta–Binomial 后验，计算比例的可信区间及超过参考比例的概率。", outcome=BINARY)
add("bayes_mcnemar", 3, "贝叶斯 McNemar", "在配对二分类的分歧记录中估计改善方向概率。",
    variables=field("同一对象的前测、后测（0/1）", 2, 2, "flag"))
add("bayes_table", 3, "贝叶斯列联表", "使用 Dirichlet 后验估计联合构成、组内概率及关联强度。",
    outcome=field("列类别", 1, 1, "category"), group=GROUP)
add("bayes_t", 3, "贝叶斯 t 检验", "对单列参考均值或两组均值差计算后验。可选择宽表配对差值。",
    variables=field("一列，或按顺序填写两列", 1, 2))
add("bayes_anova", 3, "贝叶斯方差分析", "以独立组正态模型估计每组均值后验，报告两两差异和最大均值的概率。", outcome=Y, group=GROUP)
add("bayes_corr", 3, "贝叶斯相关分析", "在 Fisher z 上使用正态先验，给出 Pearson 相关的近似后验。",
    variables=field("两个连续变量", 2, 2))
add("bayes_reg", 3, "贝叶斯线性回归", "正态–逆 Gamma 共轭回归，输出边际后验区间和参数方向概率。", outcome=Y, predictors=X)

add("latent_lpa", 4, "潜在剖面分析 LPA", "连续指标的高斯有限混合，比较候选类别数的 BIC。",
    variables=field("连续指标", 2, 20))
add("latent_lca", 4, "潜在类别分析 LCA", "类别指标的局部独立有限混合，输出类别概率与条件反应概率。",
    variables=field("二分类、定类或定序指标", 2, 20, "category"))

CLUSTER = field("群组标识", 1, 1, "label")
add("mixed_lmm", 5, "多层线性模型 LMM / HLM", "按对象、班级等分组拟合连续响应的随机截距模型，可加数值随机斜率。",
    outcome=Y, predictors=X, group=CLUSTER)
add("mixed_glmm", 5, "广义线性混合模型 GLMM", "使用变分贝叶斯拟合二项或 Poisson 随机截距模型。",
    outcome=field("二分类 0/1 或非负计数", 1, 1, "event_count"), predictors=X, group=CLUSTER)

add("qc_plot", 6, "统计图", "为过程特征生成直方图、经验累计或箱线图。", outcome=Y)
add("qc_rsm", 6, "响应面分析", "二阶响应面包含主效应、交互和平方项，估计观测范围内较优条件。",
    outcome=Y, predictors=field("连续因素", 2, 5))
add("qc_nonlinear", 6, "非线性回归（自定义公式）", "以 x 表示解释列，a–d 表示参数。使用有限函数和运算符的非线性最小二乘。",
    outcome=Y, predictors=field("横轴 x"))
add("qc_tost", 6, "等价检验", "用 TOST 检验两列对应样本的均值差是否落在事先设定的等价界值内。",
    variables=PAIR)
add("qc_doe", 6, "DOE 试验", "生成全因子试验表，可为各因素给定不同水平数。")
add("qc_uniform", 6, "均匀设计", "在 0–1 空间选取秩一格点设计，以中心化 L2 偏差比较候选方案。")
add("qc_control", 6, "质量控制图", "按行序或时间生成个体值–移动极差图，也可生成等大小子组的 X̄–R 图。",
    outcome=Y, time=field("测量时间或序号", 0, 1, "time"))
add("qc_capability", 6, "过程能力分析", "给定规格上下限并按测量顺序计算 Cp、Cpk、Pp、Ppk。",
    outcome=Y, time=field("测量时间或序号", 0, 1, "time"))
add("qc_mood", 6, "Mood 中位值检验", "以合并中位数构造组别与高低关系的列联表。", outcome=Y, group=GROUP)
add("qc_msa", 6, "测量系统分析", "平衡交叉量具 R&R。每个零件由各评测者各测相同次数。",
    outcome=Y, group=field("零件标识", 1, 1, "label"), batch=field("评测者标识", 1, 1, "label"))
add("qc_dsd", 6, "确定筛选设计 DSD", "基于会议矩阵及折叠设计生成三水平确定筛选试验。")
add("qc_doehlert", 6, "Doehlert 设计", "生成由正单纯形顶点差得到的均匀壳层试验点。")
add("qc_small_ccd", 6, "小复合设计", "筛减因子角点并保留轴点与中心点，核对二阶模型满秩。")
add("qc_mix_design", 6, "混料设计", "生成比例和为 1 的单纯形格点及中心重复。")
add("qc_rcbd", 6, "随机区组设计", "每个区组完整覆盖各处理，随机化区组内执行顺序。")
add("qc_latin", 6, "拉丁方设计", "让每个处理恰好在每个行区组与列区组出现一次。")
add("qc_bibd", 6, "BIBD 设计", "生成平衡不完全区组，报告处理重复次数及任意处理对的共现次数。")
add("qc_augment", 6, "试验设计增补", "在原设计编码范围内逐点增补，以提高二阶设计信息量。",
    variables=field("已安排的数值因素列", 2, 5))
add("qc_doe_anova", 6, "试验设计方差分析", "对分类因素拟合主效应或指定的两两交互，输出 II 型 ANOVA。",
    outcome=Y, variables=FACTORS)
add("qc_screen", 6, "试验设计筛选分析", "标准化因素的线性筛选，报告效应、p 值及因素混杂。",
    outcome=Y, predictors=field("连续或已编码的定量因素", 2, 12))
add("qc_multi", 6, "多响应优化", "逐个拟合二阶模型，按各响应的最大化、最小化或目标值合成期望度。",
    variables=field("多个连续响应", 2, 6), predictors=field("连续因素", 2, 5))
add("qc_mix_fit", 6, "混料分析", "比例非负且每行总和为 1。拟合一次或二阶 Scheffé 混料模型。",
    outcome=Y, predictors=field("混料成分比例", 2, 6))
add("qc_block_anova", 6, "区组设计分析", "对完整随机区组的处理与区组拟合加性模型。",
    outcome=Y, group=field("处理标签", 1, 1, "label"), batch=field("区组标签", 1, 1, "label"))
add("qc_taguchi_design", 6, "田口设计", "生成 2 水平或 3 水平的正交表，输出可随机化的运行顺序。")
add("qc_taguchi_fit", 6, "田口分析", "按试验组合汇总重复结果，计算信噪比与水平主效应。", outcome=Y, variables=FACTORS)
add("qc_diagnose", 6, "设计诊断", "检查设计矩阵秩、条件数、相关、VIF 和各运行的杠杆。",
    variables=field("数值或已编码的因素列", 2, 12))


DESIGN_GENERATORS = frozenset(key for key, method in SPECIAL.items() if method.category == "质量控制" and not method.fields)
