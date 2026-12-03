"""Explain the purpose and scope of parameters shown in method lessons."""
from html import escape

from .analysis_options import method_options
from .analysis_types import SCALE_METHODS, needs_outcome
from .manual_parameters import FIELD_ROLES, SUMMARY_METHODS, parameter_labels, variable_label
from .method_lessons import REGRESSION_CASES


ROLE_GUIDES = {
    "outcome": "这是案例要描述、比较或预测的结果。更换这一列会改变研究问题及结果的单位。",
    "variables": "这些列共同进入本次分析。增删字段会改变汇总口径、指标维度或纳入的完整记录。",
    "group": "用组别划分观测，以回答案例中的组间问题。改用另一列会改变比较的对象及各组样本量。",
    "predictors": "把案例中先于结果或与结果有关的已知信息作为输入。替换特征会改变模型能获得的信息。",
    "covariates": "用这一列调整不同记录的背景差异。增删协变量会改变其他变量效应的解释条件。",
    "batch": "按这列识别批次或第二个因素。纳入后会区分批次差异与主要因素的关系。",
    "time": "用这一列确定观测时间。时间顺序或间隔改变，会改变滞后、预测或风险集的含义。",
    "event": "用 1 标记实际发生事件，0 标记右删失。编码反转会让风险集和事件数产生不同含义。",
    "instruments": "案例用随机邀请产生参加时长的变化。更换工具前要确认工具相关性、独立性及排除约束。",
    "cost_variables": "把数值越低越好的指标标为成本型。方向选反会让高成本得到更高评价。",
}

GENERAL = {
    "alpha": "用常见的 0.05 作为案例判定阈值。调低会提高拒绝零假设的门槛，也会扩大对应的置信区间。应在看结果前确定。",
    "seed": "固定随机种子便于重现案例。改变种子可能改变抽样、初始化或训练测试划分。比较参数时可保持它固定。",
    "task": "",
    "test_fraction": "留出约四分之一做测试，保留较多记录用于训练。比例提高时测试样本增多，但训练数据减少。比较模型用同一划分。",
    "test_value": "参考值来自案例的标示值或管理标准。它决定要检验的基准。看过结果后改基准会改变问题。",
    "n_components": "先用较少的成分保留主要信息。增加成分可以保留更多细节，也会增加解释或建模难度。",
    "correlation_method": "Pearson 适合比较有实际单位的线性变化。若关系主要是同向或反向的单调变化，可用 Spearman 比较秩。",
    "positive_class": "识别案例中关心的事件。更换事件会改变概率、灵敏度或比值的方向，需重新核对含义。",
    "category_order": "按案例等级从低到高排列，以定义有序模型需要预测的方向。改变顺序会改变优势比的解释。",
    "horizon": "用有限步数练习短期预测。步数越大，预测会延伸到更远的观测时点，区间和误差也可能变大。",
    "lags": "先检查较近的滞后。增大滞后上限会用到更早的历史，也会减少可用于部分估计的数据。",
    "season": "周期长度按数据的观测频率填写。这里按日记录，每 7 行是一个星期。设成 12 等其他值会分解不同周期。",
    "order": "从较简的 p、d、q 开始。p 是自回归阶数，d 是差分次数，q 是移动平均阶数。改变它们会改变模型使用历史的方式。",
    "bootstrap_reps": "用有限次数在精度与耗时之间折中。增加次数有助于稳定随机近似的区间端点或置换 p 值。",
    "quantile": "0.5 回答典型的条件中位数。改为 0.9 可研究较长等待时间一侧，与均值回归回答的问题不同。",
    "penalty": "以常用强度起步。改变惩罚会影响模型拟合与复杂度，宜对照验证结果和系数，而非只看训练拟合。",
    "min_support": "先要求规则由一定比例的记录支撑。降低阈值更容易发现小众组合，也会增加不稳定规则。",
    "weights": "案例先以等权作为基准。自定权重应体现明确的业务优先级，改动后要重看得分和排名。",
}

OPTION_GUIDES = {
    "criterion": "分类默认用基尼不纯度，选择可以让故障与正常更集中于不同子节点的分裂。回归默认用平方误差，优先减少叶内连续读数的波动。绝对误差对极端读数更稳健，训练通常更慢。",
    "feature_rule": "示例只有少量可用输入。分类森林用平方根规则让树看到不同特征，回归森林默认允许全部特征参与每次竞争。减少候选数通常增强树之间的差异，也可能漏掉重要特征。",
    "min_samples_split": "案例样本量适中，默认允许较小节点尝试分裂。调高会阻止样本少的节点继续分支，可能降低过拟合。",
    "min_samples_leaf": "每个末端保留至少几条训练记录，避免凭单条记录作出判断。增大叶节点最小样本量会让预测更平滑。",
    "max_depth": "单树案例限制深度，便于阅读分支。森林可以先靠叶节点条件限制复杂度。缩短深度能压住过拟合，也可能遗漏细节。",
    "n_estimators": "用足够多的树作初始比较。森林加树通常让平均预测更稳定但增加耗时。对提升树，增加轮数还会继续拟合残差，需留意过拟合。",
    "bootstrap": "森林开启后各树用不同的有放回训练样本，减小树之间的相似性。关闭后没有相应的袋外评价来源。",
    "oob_score": "这里已有独立测试集，所以默认关闭。启用后另外报告训练集的袋外指标，分类为准确率，回归为 R²。",
    "bins": "默认根据观测自动选箱，便于先检查整体分布。箱数少会合并局部变化，箱数多会使小样本图更零碎。",
    "covariance": "案例先用 HC3，应对线性模型中残差波动可能不一致的情况。改估计法会影响区间和 p 值，一般不改 OLS 系数本身。",
    "adjustment": "先用 Holm 控制同一比较族的总体误报率。Bonferroni 通常更保守，BH 回答的是控制发现中的错误比例。",
    "alternative": "案例没有在观测前确定单一方向，所以默认双侧。若设计事先限定方向，可改单侧，p 值的计算随之改变。",
    "plot_rows": "示例很小，默认可以纳入全部有效观测。降低上限只取前若干行，若行按时间或分组排好，可能漏掉后续群体。",
    "missing_rows": "示例先按各方法规则处理缺失。改为有缺失就停止可帮助你先核对编码和缺失来源，避免不同分析使用不同样本。",
    "learning_rate": "以默认更新幅度起步。较低学习率通常需要更多轮才能达到相似拟合，宜与迭代次数一起比较。",
    "max_iter": "为模型提供足够的求解步数。若出现未收敛提示，可适当提高上限并核对数据尺度或共线性。",
    "tolerance": "这是迭代停止时允许的误差。调低通常计算更久，已收敛的结果不一定会有实质变化。",
    "whiten": "默认保留各成分本身的方差。白化会把得分缩放到相近尺度，适用于后续方法需要等尺度输入时。",
    "kernel": "先用径向基核捕捉读数之间可能的弯曲关系。线性核更适合近似直线边界，也便于做基线比较。",
}


def role_reason(plan, role):
    kind = plan.kind
    if role == "outcome" and kind.startswith("ml_"):
        return ("这列是下一次巡检的实测读数，模型预测连续数值。" if plan.task == "regression"
                else "这列记录后续是否故障，模型训练时学习状态标签。")
    if role == "predictors" and kind.startswith("viz_"):
        return "这列决定横坐标。更换该列会改变图所展示的关系，ROC 图中它用于排列预测分数。"
    if role == "group" and plan.subject:
        return f"条件列区分同一个人的不同测量。结合「{plan.subject}」配对，可比较同一对象的变化。"
    if role == "variables" and kind == "viz_bubble":
        return "用非负的通勤天数定义气泡面积。改变这列只会改变第三个可视化维度。"
    if role == "variables" and kind in SCALE_METHODS:
        return "这几道题衡量相关的行为。核对评分方向与尺度，反向题未经转换会改变相关、信度或载荷结构。"
    if role == "covariates" and kind in {"mediation", "moderation"}:
        return ("中介变量给出案例设想的关联路径。选择不同中介，间接效应回答的问题也不同。" if kind == "mediation"
                else "调节变量刻画培训效果随经验变化的幅度，模型会估计交互项。")
    return ROLE_GUIDES[role]


def parameter_sections(plan):
    fields = []
    for role in FIELD_ROLES:
        if role == "outcome" and (plan.kind in SUMMARY_METHODS or not needs_outcome(plan.kind, plan.variables)):
            continue
        value = getattr(plan, role)
        if value:
            label = variable_label(plan.kind, "costs" if role == "cost_variables" else role)
            fields.append((label, "、".join(value) if isinstance(value, list) else value, role_reason(plan, role)))
    from .special_catalog import SPECIAL
    if plan.kind not in SPECIAL:
        fields.append(("样本类型", "配对 / 重复测量" if plan.subject else "独立样本",
                   f"用「{plan.subject}」匹配同一对象，保留测量之间的依赖。" if plan.subject
                   else "案例按一行一个独立对象处理。若实际存在重复测量，应先区分对象与测量条件。"))
    settings = []
    for key, label in parameter_labels(plan.kind).items():
        value = getattr(plan, key)
        if key == "task":
            value = "回归" if plan.task == "regression" else "分类"
            reason = ("输出带单位的读数，用 MAE、RMSE、R² 评价。"
                      if plan.task == "regression" else "输出故障或正常状态，用混淆矩阵与准确率评价。")
            if plan.kind in REGRESSION_CASES:
                reason += " 可用表单的「任务类型」切换另一个案例，数据与推荐参数会一起切换。"
        elif key == "test_value" and plan.kind == "rwg":
            reason = "案例使用 1–5 分量尺，因此用 5 个类别计算随机作答的理论方差。类别数会影响一致性基准。"
        elif key == "n_components" and plan.kind in {"kmeans", "hierarchical"}:
            reason = "这个示例模拟了三种观测群。簇数过少会合并群体，过多会切碎群体，结合簇中心与轮廓系数判断。"
        else:
            reason = GENERAL[key]
        if isinstance(value, (list, tuple)):
            value = "、".join(map(str, value)) or ("等权" if key == "weights" else "未指定")
        if key == "test_fraction":
            value = f"{value:.0%}"
        settings.append((label, value, reason))
    if plan.kind in SCALE_METHODS:
        settings.append(("题项计分和方向", "已核实" if plan.scale_confirmed else "须核实",
                         "案例题项同向计分。若换成反向题，先统一方向再计算。"))
    advanced = []
    for spec in method_options(plan.kind, plan.task):
        if spec.key == "max_features" and plan.options.get("feature_rule") != "count":
            continue
        value = plan.options.get(spec.key, spec.default)
        display = dict(spec.choices).get(value, value if value is not None else "自动 / 不限制")
        advanced.append((spec.label, display, OPTION_GUIDES.get(spec.key, spec.description)))
    return [("变量和样本", fields), ("基本参数", settings), ("更多参数", advanced)]


OUTPUT_GUIDES = {
    "通用方法": "先核对结果表的有效样本和分母，再用组间差异、区间或图形判断现象的实际幅度。有检验时，p 值只回答对应的原假设。",
    "问卷研究": "先看题项、类别或作答分母。题项统计用于定位需要核对的题目，量表整体质量还取决于题义、计分和结构。",
    "可视化": "先看坐标轴、颜色、统计单位及实际绘图行数。结果页会指出图中可以核对的数值，例如峰值区间、组间中位数或最强关联。",
    "进阶方法": "聚类先核对人数和各簇的原始量纲特征。降维结合载荷与解释比例。回归系数须在模型指定的参照与控制条件下解读。",
    "实验/医学研究": "先确认独立、配对或删失结构。比较效应方向和估计范围，避免把单个 p 值、OR 或风险比直接换成实际风险。",
    "综合评价": "把权重、指标方向和各对象得分一起看。得分与排名只对应当前评价口径，权重或纳入对象变化后需重新比较。",
    "计量经济研究": "时序输出先核对日期间隔和滞后定义，并检查预测区间。模型诊断和回归结果用来判断所选假设与数据是否相容。",
    "机器学习": "先核对训练与测试划分，再把结果同一个简单基线比较。真实应用还要在新批次数据上验证。",
    "Meta荟萃分析": "森林图显示单项研究与合并效应。核对效应量、区间及异质性，研究口径一致才适合合并。",
    "Power功效分析": "曲线展示指定效应与显著性水平下的功效。比较几个合理效应与样本流失情景。",
    "金融研究": "核对时间频率、收益尺度与估计窗口。历史结果依赖样本期间和方法假设。",
    "贝叶斯推断": "后验区间和概率均以所用模型与先验为条件。对照不同先验可检查结论敏感度。",
    "潜变量分析": "先看收敛候选的 BIC，再比较各类分布和样本归属概率。",
    "GLMM与混合建模": "固定项描述解释变量差异，随机项描述群组差异。检查方差成分和拟合是否收敛。",
    "质量控制": "核对运行顺序、因素水平或规格来源，再看实验平衡、拟合和过程稳定性。",
}


def output_guide(lesson):
    from .catalog import METHODS

    plan = lesson.plan
    guide = [lesson.reading, OUTPUT_GUIDES[METHODS[plan.kind].category]]
    if plan.kind.startswith("ml_"):
        guide.append("回归先读 MAE 的原始单位、对大误差更敏感的 RMSE，以及与均值参照比较的 R²。"
                     if plan.task == "regression" else
                     "分类先用混淆矩阵找出最常出现的误判，再看准确率和各类别召回率。"
                     "ROC AUC 衡量分数排序能力，解读时需确认哪一个类别是事件。")
    return guide


def parameter_table(rows, *, current=False):
    heading = "本次取值" if current else "推荐取值"
    return (
        '<table cellspacing="0" cellpadding="7" width="100%">'
        f'<tr><td width="28%"><b>参数</b></td><td><b>{heading}及作用</b></td></tr>'
        + "".join(f"<tr><td><b>{escape(label)}</b></td><td><b>{escape(str(value))}</b>"
                  f"<br>{escape(reason)}</td></tr>" for label, value, reason in rows)
        + "</table>"
    )
