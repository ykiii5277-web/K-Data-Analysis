"""Editable parameters for the specialist catalog."""
from .analysis_options import Option, choice, number, toggle


def text(key, label, default, description):
    return Option(key, label, default, description, text=True)


POOL = choice("meta_model", "合并模型", "both", "随机效应使用 Paule–Mandel 估计异质性。",
              both="同时报告", fixed="固定效应", random="随机效应")
POWER_MODE = choice("solve", "求解目标", "power", "给定样本量求功效，或给定目标功效求最小整数样本量。",
                    power="功效", n="样本量")
TARGET = number("target_power", "目标功效", .8, .1, .999, "仅在求样本量时用。")
N = number("sample_n", "计划总样本量", 100, 4, 100000, "按研究设计分配总样本量。")
EFFECT = number("effect", "效应量", .5, .001, 10., "采用案例假定的标准化效应。")
GROUPS = number("groups", "等样本组数", 3, 2, 30, "用于等比例组间设计。")
RATIO = number("allocation", "组2 / 组1 的样本比", 1., .1, 10., "按此比例分配总样本量。")
P0 = number("p0", "参考概率", .3, .001, .999, "指定对照或参照组的概率。")
P1 = number("p1", "对照比较概率", .45, .001, .999, "指定另一组的概率。")
FREQ = number("periods", "每年周期数", 252, 1, 10000, "日频交易数据通常设为 252。")
PRIOR_A = number("prior_a", "Beta / Dirichlet 先验 a", 1., .01, 100., "虚拟成功数或各格的伪计数。")
PRIOR_B = number("prior_b", "Beta 先验 b", 1., .01, 100., "虚拟未成事件数。")
DRAWS = number("draws", "后验抽样次数", 6000, 1000, 30000, "重复抽样近似比较概率和分位数。")
FACTORS = number("factor_count", "因素数", 3, 2, 10, "输入要安排的不同因素数。")
CENTERS = number("centers", "中心点重复数", 1, 0, 20, "中心重复用来评估纯误差。")
RUNS = number("runs", "运行数", 12, 3, 150, "设计表内的运行数量。")
RANDOMIZE = toggle("shuffle", "随机化运行顺序", True, "在允许的设计结构内按随机种子打乱顺序。")
LOW = number("lower", "规格 / 等价下限", -.5, -1e9, 1e9, "应来自工程规格或预先设定的等价边界。")
HIGH = number("upper", "规格 / 等价上限", .5, -1e9, 1e9, "应来自工程规格或预先设定的等价边界。")
SUBGROUP = number("subgroup", "每子组观测数", 1, 1, 25, "1 使用个体值与移动极差；2–25 表示连续划为等大小子组。")
COMPONENTS = number("max_classes", "最多比较到几类", 4, 2, 8, "对 1 到此上限分别拟合和比较 BIC。")
INTERACT = toggle("interactions", "纳入两两交互", False, "需要足够运行数与独立自由度。")
SPECIAL_OPTIONS = {
    "meta_continuous": (POOL, choice("effect_type", "效应尺度", "md", "同量纲选 MD，异量纲选 Hedges g。", md="均值差", smd="Hedges g")),
    "meta_binary": (POOL, choice("effect_type", "效应尺度", "rr", "零格时可应用半个事件校正。", rr="风险比", oratio="优势比", rd="风险差"),
                    toggle("zero_correction", "零格校正", True, "对有零格的研究四个格都加 0.5。")),
    "meta_proportion": (POOL,), "meta_mean": (POOL,), "meta_corr": (POOL,), "meta_iv": (POOL,),
    "meta_ratio": (POOL, choice("ratio_type", "比值类型", "oratio", "同一次必须使用同一种比值。",
                                oratio="OR", hr="HR")),
    "meta_p": (choice("p_method", "合并检验", "fisher", "输入相互独立的同向检验 p 值。",
                      fisher="Fisher", stouffer="Stouffer", tippett="Tippett"),),
    "power_principles": (POWER_MODE, N, TARGET, EFFECT, RATIO),
    "power_mean": (POWER_MODE, N, TARGET, EFFECT, RATIO, choice("mean_design", "设计", "independent",
        "配对使用差值标准差，输入的样本数代表配对数。", independent="两独立组", paired="配对", one="单组")),
    "power_anova": (POWER_MODE, number("sample_n", "计划总样本量", 102, 4, 99999, "需是组数的整数倍。"), TARGET, EFFECT, GROUPS),
    "power_ratio": (POWER_MODE, N, TARGET, P0, P1, RATIO),
    "power_corr": (POWER_MODE, N, TARGET, number("r", "假设相关系数", .3, -.999, .999, "与零相关比较。")),
    "power_linear": (POWER_MODE, N, TARGET, number("r2_full", "完整模型 R²", .2, .001, .99, "包含全部预测项。"),
        number("r2_base", "缩减模型 R²", 0., 0., .98, "不含要检验的预测项。"),
        number("predictor_count", "完整模型预测变量数", 4, 1, 60, "不含截距。"),
        number("tested_count", "需检验的预测变量数", 4, 1, 60, "为完整模型与缩减模型参数数目之差。")),
    "power_glm": (POWER_MODE, N, TARGET, choice("glm_family", "分布", "binary", "按等长观察窗和独立记录近似。",
        binary="二项 Logistic", poisson="Poisson"), P0, P1, RATIO,
        number("rate0", "参照组每窗事件率", 1., .001, 100., "Poisson 方案使用。"),
        number("rate1", "比较组每窗事件率", 1.4, .001, 100., "Poisson 方案使用。")),
    "fin_event": (number("event_row", "事件所在行（排序后从 1 开始）", 91, 3, 200000, "选择事件交易日。"),
        number("est_window", "估计窗长度", 60, 10, 1500, "在事件窗开始前取连续交易日拟合市场模型。"),
        number("event_before", "事件前交易日数", 3, 0, 60, "事件窗口左端。"),
        number("event_after", "事件后交易日数", 3, 0, 60, "事件窗口右端。")),
    "fin_factor": (number("hac_lags", "HAC 滞后", 5, 0, 100, "控制自相关稳健标准误的 Bartlett 带宽。"),),
    "fin_performance": (FREQ, number("risk_free", "每期无风险收益率", 0., -.99, 1., "小数，与策略收益同一频率。")),
    "fin_portfolio": (FREQ, choice("objective", "优化目标", "min_var", "只做多，权重和为 1。",
                                  min_var="最小方差", mean_var="均值–方差"),
                      number("aversion", "风险厌恶", 5., .01, 1000., "均值–方差目标中的方差惩罚。")),
    "fin_returns": (choice("return_type", "收益口径", "simple", "前一期价格为分母。", simple="简单收益率", log="对数收益率"),),
    "fin_risk": (choice("risk_method", "估计模型", "historical", "符号以损失为正。",
                        historical="历史模拟", gaussian="正态近似"),
                 number("confidence", "置信水平", .95, .8, .999, "例如 95% 的 VaR 对应最差 5% 的尾部。")),
    "bayes_prop": (PRIOR_A, PRIOR_B, P0),
    "bayes_mcnemar": (PRIOR_A, PRIOR_B),
    "bayes_table": (PRIOR_A, DRAWS),
    "bayes_t": (choice("comparison", "两列设计", "paired", "一列时比较参考均值。",
                       paired="同一对象配对", independent="两独立样本"), DRAWS,
                number("reference", "单列参考均值", 0., -1e9, 1e9, "一列时生效。")),
    "bayes_anova": (DRAWS,),
    "bayes_corr": (number("prior_sd", "Fisher z 先验标准差", 1., .01, 10., "先验中心为零。"),),
    "bayes_reg": (number("prior_scale", "系数先验尺度", 10., .01, 1000., "以残差方差倍数控制系数先验方差。"),),
    "latent_lpa": (COMPONENTS, choice("covariance", "类内协方差结构", "diag", "对角模型假定类内各指标独立。",
        diag="对角各类不同", tied="共用矩阵", full="各类完整矩阵"),),
    "latent_lca": (COMPONENTS, number("initializations", "随机初值次数", 6, 2, 25, "为每个类别数从多个初值拟合。")),
    "mixed_lmm": (toggle("reml", "REML", True, "估计方差成分；固定项模型比较宜用 ML。"),
                  toggle("random_slope", "首个解释变量设随机斜率", False, "每组须有该字段的组内变异。")),
    "mixed_glmm": (choice("glm_family", "分布", "binary", "给定组内随机截距的二项或 Poisson。",
                          binary="二项 Logistic", poisson="Poisson"),),
    "qc_plot": (choice("plot_kind", "统计图类型", "hist", "直方图、经验累计分布或箱线图。",
                       hist="直方图", ecdf="经验累计分布", box="箱线图"),),
    "qc_nonlinear": (text("formula", "方程右侧", "a*exp(-b*x)+c", "使用 x 及 a、b、c、d。函数可用 exp、log、sqrt、sin、cos、tanh。"),
                     text("initial", "初始参数（逗号分隔）", "4,0.3,1", "按公式实际出现的参数字母顺序填写。")),
    "qc_tost": (LOW, HIGH, toggle("paired", "同一对象配对", True, "关闭后按 Welch 独立样本等价检验。")),
    "qc_doe": (FACTORS, text("levels", "各因素水平数", "", "按逗号分隔填写，例如 2,3,2。空值为全部 2 水平。"), RANDOMIZE),
    "qc_uniform": (FACTORS, RUNS, RANDOMIZE),
    "qc_control": (SUBGROUP,),
    "qc_capability": (LOW, HIGH, SUBGROUP),
    "qc_msa": (number("spec_width", "公差宽度", 0., 0., 1e9, "为 0 时不计算占公差百分比。"),),
    "qc_dsd": (FACTORS, RANDOMIZE),
    "qc_doehlert": (FACTORS, CENTERS, RANDOMIZE),
    "qc_small_ccd": (FACTORS, CENTERS, RANDOMIZE),
    "qc_mix_design": (FACTORS, CENTERS, number("degree", "格点阶数", 2, 1, 8, "各成分份额以 1/阶数递增。"), RANDOMIZE),
    "qc_rcbd": (number("treatments", "处理数", 4, 2, 30, "每个区组完整包含各处理。"),
                number("blocks", "区组数", 5, 2, 100, "区组数决定重复量。"), RANDOMIZE),
    "qc_latin": (number("treatments", "处理数 / 方阵阶数", 4, 3, 20, "行列区组各有同样的水平数。"), RANDOMIZE),
    "qc_bibd": (number("treatments", "处理数", 7, 3, 18, "块内安排其中一部分处理。"),
                number("block_size", "块大小", 3, 2, 12, "每个区组容纳的不同处理数。"), RANDOMIZE),
    "qc_augment": (number("added_runs", "增补运行数", 4, 1, 30, "从原因素低、中、高水平的候选点挑选。"),),
    "qc_doe_anova": (INTERACT,),
    "qc_multi": (text("goals", "各响应目标", "max,min", "依变量次序填写 max、min 或具体目标数值。"),
                 text("weights", "各响应权重", "", "默认等权，或按同一顺序填写正数。")),
    "qc_mix_fit": (toggle("quadratic", "拟合二阶 Scheffé", True, "加入各成分比例乘积。"),),
    "qc_taguchi_design": (FACTORS, choice("array_family", "正交表", "l9", "最多因素数取决于正交表列数。",
        l4="L4（2 水平）", l8="L8（2 水平）", l9="L9（3 水平）", l16="L16（2 水平）", l27="L27（3 水平）"), RANDOMIZE),
    "qc_taguchi_fit": (choice("sn_kind", "目标方向", "larger", "望大型和望小型要求值大于零。望目型要求重复测量。",
        larger="望大", smaller="望小", nominal="望目"),),
    "qc_diagnose": (toggle("quadratic", "诊断二阶模型", False, "增加平方和交互项。"),),
}
