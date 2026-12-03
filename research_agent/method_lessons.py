"""Scenarios, simulated observations and recommended plans for method practice."""
from dataclasses import dataclass
from zlib import crc32

import numpy as np
import pandas as pd

from .catalog import METHODS
from .manual_parameters import SUMMARY_METHODS
from .analysis_types import needs_outcome
from .models import AnalysisPlan
from .variable_info import infer_dictionary


@dataclass(frozen=True)
class Lesson:
    title: str
    scenario: str
    observation: str
    reading: str
    frame: pd.DataFrame
    book: dict
    plan: AnalysisPlan


# Each line defines a separate practice question and what its output can answer.
GUIDES = {
    key: (family, title, question, reading)
    for family, rows in {
        "commute": """
frequency|通勤方式普查|某单位统计员工使用哪种交通工具上班。|比较各通勤方式的频数和有效百分比。后者的分母是该字段非缺失的员工数。
classified_summary|通勤分组台账|运营组想按通勤方式汇总每天花费的时间和路程。|先比较各组有效人数，再看组内均值与中位数。人数较少的组概括起来更不稳定。
descriptive|通勤体验抽样|工会调查员工单程通勤需要多久，以及极端耗时有多常见。|比较均值、中位数和四分位距。均值比中位数高时，可查看右尾是否有少量耗时很长的人。
crosstab|交通方式与迟到|检查不同通勤方式的员工是否同样容易迟到。|读交叉计数和组内比例，再看卡方 p 值与效应量。期望频数过小时，常规卡方近似可能不稳。
correlation|通勤半径与耗时|希望知道住得越远，单程通勤是否越久。|相关系数表示方向和强度。先看散点，再比较 Pearson 的线性关系和 Spearman 的单调关系。
normality|通勤时长分布诊断|在做均值推断前检查通勤时长的分布特征。|结合 Q–Q 图和正态性检验。偏离参考线的方向能帮助区分偏态、长尾和离群点。
viz_scatter|通勤路程与用时|把每位员工的路程与耗时配成一个点，按通勤方式着色。|先看整体方向，再看同等路程下各方式的离散程度。重叠的点可能遮住人数。
viz_hist|通勤高峰的时长分布|根据单程耗时评估接驳班车是否需要分多个发车时段。|横轴是时长区间，纵轴为频数或所选统计量。试着改变分箱数，观察长尾是否依然清楚。
viz_box|不同交通工具的耗时|横向比较不同通勤方式的典型耗时和波动。|箱中线是中位数，箱体覆盖中间一半。须线外的点是按绘图规则标记的观测，仍需核对具体记录。
viz_error|接驳方式的平均耗时|想比较各种通勤方式的平均耗时，同时显示估计精度。|按所选设置区分标准差、标准误和置信区间。误差线重叠与否不能直接替代组间检验。
viz_qq|通勤分布的分位数检查|绘制理论分位数与观测分位数，寻找通勤时长的偏态。|Q–Q 图关注分位数位置，P–P 图比较累计概率。尾部偏离比较明显时，先检查极端路况。
viz_violin|通勤分布的形状|不仅比较典型耗时，还希望看到不同交通方式是否存在多个峰。|同一高度下越宽表示估计密度越大。小样本分组的形状容易受平滑带宽影响。
viz_kde|通勤时长的平滑分布|用平滑密度图观察通勤时长主要集中在哪些区间。|曲线下面积归一化。调节带宽并检查主要峰是否稳定，避免把每个小波动都解释为群体差异。
viz_pie|交通工具份额|展示这次调查中各种通勤方式的占比。|每个扇区是选中类别在有效回答中的占比。类别太多时很难从角度判断差距。
viz_pareto|通勤的问题来源|后勤团队统计迟到反馈中不同原因，优先解决覆盖人数最多的原因。|柱高是频数，折线是累计比例。沿折线可读出优先处理前几类能覆盖多少反馈。
viz_bubble|通勤服务需求|把距离与用时放在两个轴上，并以每周通勤天数表示气泡大小。|同时观察位置和面积，大圆表示更多通勤天数。先读坐标，再看大小和分组颜色。
""",
        "trial": """
anova|照明方案与生产效率|对独立班组试用三种照明方案，比较质检操作的平均用时。|先看总体检验及各组描述。总体差异只表明至少一组不同，成对比较再看校正结果。
independent_t|两种工单界面|不同员工各试用一种工单界面，比较完成用时。|看均值差、置信区间和 Welch p 值。先确认差值按哪一组减哪一组计算。
nonparametric|包装工位作业时间|三个独立工位的操作时间分布偏斜，希望比较作业时间的分布。|先读组内中位数、秩检验和校正后的组间比较。分布形状不同时，秩检验也可能反映离散差异。
levene|操作一致性检查|比较各工位完成时间的波动大小。|Levene 检验针对离散程度。若 p 值较小，再结合各组标准差判断哪组更不稳定。
two_sample_ks|两种取件流程|比较两种取件流程的整体耗时分布。|D 是两条经验分布曲线的最大垂直距离。差异可来自位置、离散或形状。
permutation|标签界面对工时的影响|通过独立随机分配给员工使用两种标签界面，比较均值差。|置换分组标签可形成零假设下的差值分布。增加置换次数后 p 值通常更稳定。
tukey|三种仪表布局|在同方差的独立班组试验后，找出差异较明显的仪表布局。|查看经 Tukey 校正的组间差、区间和 p 值。先确认独立性和各组方差条件。
two_way_anova|照明和班次试验|记录三种照明与两个班次的每种组合下的操作用时。|先判断交互项，再读主效应。交互较强时，应看各班次内的照明差异。
three_way_anova|操作台多因素试验|比较照明、班次、设备版本是否共同影响同一任务的完成用时。|从最高阶交互向下读。某组合样本太少时，即使均值差大也应谨慎。
ancova|培训后的作业效率|比较三种培训后完成任务的耗时，同时调整员工在培训前的经验水平。|查看调整后的组别差异。解释前检查各组内经验与耗时关系是否近似平行。
""",
        "paired": """
paired_t|站姿桌的前后测试|同一批员工分别在两种桌面条件下完成任务，用每人自己的用时作对照。|看配对差的均值与区间。每位员工要有两条记录，按员工编号匹配。
wilcoxon|新排班表的配对试用|同一批员工体验两种排班表，比较填报工时。|Wilcoxon 给非零配对差排序。留意减法方向、零差的处理和可用配对数。
friedman|三种训练环节|同一批员工完成三套训练任务，比较不同任务中的用时位置。|Friedman 在每位员工内部排序。总体差异后再查看校正后的成对比较。
repeated_anova|三轮练习成绩|观察同一批员工在三轮实操中的平均完成用时是否改变。|看条件总体检验与组内描述。用员工编号配对，不能把三轮记录当成不同人。
""",
        "scores": """
reliability|学习投入量表|五道同向评分题用于衡量同一种学习投入。|Cronbach α 概括内部一致性。还要看校正题总相关和删题后的变化，α 高也不说明量表只有一个维度。
item_analysis|培训参与问卷题项筛查|想找出和其余题目表现不太一致的参与度题项。|检查各题的校正题总相关、均值和删题诊断。先核实反向计分，再判断是否修改题目。
harman|同一问卷来源偏差|同一份调查同时收集学习投入多个题项，想做单因子筛查。|第一因子解释比例是初步线索。单靠这个比例无法排除共同方法偏差。
rwg|同组教练的评分|多名教练给同一组的合作行为打分，希望评估他们是否一致。|以实际评分等级设量尺类别数，再看组内方差相对随机评分基准的大小。接近 1 表示更一致。
factor_analysis|学习投入的潜在维度|从五个调查题项检查能否得到专注程度和主动参与两个潜在维度。|对照载荷看每题主要属于哪个因子。多重载荷较大的题项需要结合原文解释。
pca|学习行为压缩|用少量综合分概括任务准备、复盘等相关的学习行为。|比较解释方差和载荷。主成分是原变量的线性组合，可以同时保留多个原始指标的信息。
efa|培训投入量表结构|探索专注与主动参与两个维度是否都能从调查题目中辨认出来。|先读分布和载荷，再看因子之间能否清楚解释。因子正负号可整体翻转，含义应以题目为准。
""",
        "flags": """
multiple_response|开放日活动偏好|参观者可勾选实验展、校史馆和讲座中的任意活动。|有效个案百分比的分母是该题的有效答卷人数，多个选项的百分比之和可能超过 100%。
cochran_q|三种设备的配对识别|每位检查员都试用三个识别设备，记录每次是否识别成功。|总体检验比较同一批人三个条件的成功率。若要知道具体哪两个设备不同，再看配对比较。
apriori|配件订单同购|每行是一个购物篮，要找可能一起购买的配件组合。|支持度是共同出现比例，置信度是给定前项后的比例，提升度与无关联基准 1 比较。
""",
        "categorical": """
correspondence|访客与服务偏好|比较不同年龄层的访客通常喜欢哪类文化服务。|查看类别的相对位置和维度贡献，并返回交叉表核对，避免只凭两个点距离解释。
medical_chi|诊疗班次与复诊|比较诊疗班次之间的复诊记录分布。|在独立观测前提下，用卡方 p 值判断关联证据，再结合组内复诊率与效应量解读。
fisher|小样本随访完成率|对少量独立参与者比较提醒组与常规组的随访完成状态。|Fisher 按四格计数得到精确 p 值。报告两组完成率，并核对方向和样本量。
odds_ratio|提醒与随访完成优势比|比较提醒组与常规组的随访完成优势。|OR 大于或小于 1 的意义取决于行列排序。置信区间跨 1 时，效应方向仍不确定。
kappa|两名筛查员的一致性|两名筛查员独立标记同一批材料是否合格。|Kappa 调整随机一致的期望，配合交叉表检查双方哪里最常分歧。类别极度失衡会影响 Kappa。
mcnemar|同一批材料的前后判定|材料换用新判定流程前后各记一次是否合格。|配对卡方重点比较两种不一致的方向。只看前后总体合格率会丢失配对信息。
""",
        "continuous": """
regression|仓库订单处理时间|用订单行数和库区移动距离解释订单处理时间。|系数表示其他变量固定时，自变量变化一个单位对应的平均差。核查残差、区间和异常订单。
one_sample|包装净重核查|试产记录每袋净重，检查平均值是否偏离标示净重。|参考值应事先设定。看均值差、置信区间及偏差是否足以影响实际交付。
sign_test|车间噪声控制|检查现场噪声是否大多高于事先设定的管理参考值。|符号检验统计高于和低于参考值的样本，通常忽略相等项，不利用偏离幅度。
one_wilcoxon|单件出库时间|检查设备达到承诺的出库时间水平了吗。|带符号秩同时使用差值的正负和排序。解释为位置变化时留意差值分布的对称性。
nps|校园服务推荐度|调查学生愿意推荐校园服务的程度，记录原始 0–10 分。|净推荐值是推荐者比例减去贬损者比例。7–8 分为中立者，仍计入分母。
mediation|练习与记忆成绩|关注练习时长是否通过提高复习次数与最终记忆成绩产生间接关联。|先看 X 与中介的关联，再看间接效应的 Bootstrap 区间。实验设计和混杂控制决定是否能解释为因果。
moderation|培训时间和经验的交互|想判断培训时间和成绩的关系是否随员工的既往经验而不同。|看交互项的方向和区间。主要效应对应另一个变量处于中心化后的参考位置。
retest|两次握力复测|同一人间隔一天用同一设备测握力，考察两次排序是否一致。|相关系数衡量排序或线性关联。两次结果整体偏高时也可能有很高的相关，应另看差值。
icc|三名评定者的量化评分|三位评定者给每位学员打技能分，想考察单个评定者的绝对一致性。|看 ICC(2,1) 并核对其口径为双向随机、单次测量、绝对一致。高相关不自动代表分数相同。
bland_altman|两台握力仪的一致性|同一人分别用两台仪器测握力，估计两台仪器的读数差异。|横轴是两次结果的均值，纵轴是两次结果的差。把平均偏倚和一致性界限与业务容差比较。
viz_heatmap|温室环境指标关系|想看温度、湿度和照度中哪些指标经常一起升降。|先读色标，再看系数和成对关系。相邻颜色相同不说明变量可互相替代。
viz_radar|课程体验评分|同一量尺记录课程内容、练习支持、节奏和反馈评分，绘制整体体验轮廓。|各轴的量尺必须可比。改变轴的顺序会改变形状，关注各轴具体数值。
viz_forest|多条生产线的均值区间|把几条独立生产线的质检分数画成点与区间，用同一尺度比较。|点表示各列均值，横线表示均值的不确定性。这里没有汇总效应量或正式的荟萃分析。
viz_wordcloud|图书馆服务意见|把简短反馈标签按出现频数绘成词云。|字号反映完整标签的频数。相近表述应先标准化，此案例没有自动分词。
viz_quadrant|服务体验优先级|按重要性和满意度把服务项目划入优先改进等区域。|先核对横纵轴以及分割线的设定。象限用于组织优先级，不给出显著性证据。
viz_line|两种电池的放电曲线|依次记录两种电池的放电分钟数及剩余电压。|沿各组的时间轴查看衰减速度，避免把不同电池的观测连成同一条线。
partial_corr|温度与能耗的净关联|室外温度和空调用电同时随入住率变化，想控制入住率后再看关系。|比较控制前后相关系数。残差相关控制的是所选变量，未测量的因素仍可能影响关系。
quantile|门诊排队时间的长尾|希望知道就诊人数对较长等待时间的关系是否和典型等待时间不同。|分位点 0.5 对应条件中位数。改为 0.75 或 0.9 再看系数是否变化。
ridge|物流相关特征建模|订单量和拣货件数高度相关，需要使运力估计更稳定。|岭惩罚将系数向零收缩。比较惩罚强弱下模型表现，不直接把正则化系数当作显著性结论。
lasso|用电特征取舍|预测楼宇耗电，希望减少很弱的解释变量。|观察较大惩罚下哪些系数归零。变量入选可能受特征相关和惩罚强度影响。
pls|原料质检指标压缩|由多项相关的原料检测指标估计成品强度。|在潜在成分少于自变量数的情况下检查预测表现。训练拟合改善仍需用验证数据确认。
curve|施肥量与产量|在试验观测区间内，产量可能随施肥先上升再回落。|二次项的方向体现弯曲方向。拐点必须结合采样区间，区间外外推容易失真。
ols|门店客流与销售额|估计客流变化与销售额变化的平均关系。|查看斜率、区间与拟合指标。残差与客流关系不稳定时，先检查模型和数据条件。
robust|异常订单下的运费关系|一些特殊大件订单运费明显偏高，想让估计不过度受它们影响。|Huber 回归会降低大残差记录的影响。可与 OLS 比较斜率，并核对异常订单是否属于目标群体。
heteroscedasticity|客流模型的残差波动|检查繁忙门店的销售额残差是否比低客流时更分散。|较小的检验 p 值提示误差方差随特征改变。结合残差图检查形态，再考虑稳健推断。
iv2sls|培训名额与技能变化|模拟用随机发放的培训邀请作为实际参加时长的工具。|先检查工具与实际培训的第一阶段关系。排除约束和独立性需要研究设计支撑，不能从回归表直接证明。
runs|流水线工单序列|保留工单到达顺序，检查操作用时高低是否存在明显成串。|游程太少或太多都可能偏离随机排列。重排行会改变问题和检验结论。
""",
        "cluster": """
kmeans|运动参与画像|按周锻炼频次、运动时长和静息心率找出大致相似的人群。|先读各簇样本量，再用原单位解释簇中心。比较不同簇数时也要看稳定性和可解释性。
hierarchical|商圈门店分型|用客流、客单价和周均复购率把相近门店逐步合并。|观察分组规模，并比较 Ward 与其他联接规则是否产生相近结构。
dbscan|传感站读数组群|识别温度、湿度、颗粒物水平相近的读数组以及离群观测。|簇编号 -1 指噪声点。邻域半径和最少样本量会影响簇及噪声比例。
""",
        "model": """
logistic|设备故障风险|用运行时长和振动幅值描述设备发生故障的概率。|先核对事件类别，再看系数或优势比。指数化系数对应优势变化，不等同于概率百分点。
probit|设备告警响应|根据振动和负荷估计告警是否得到响应。|系数描述潜在指数方向。要换算成发生概率需经过正态分布函数，随特征水平改变。
multinomial|售后处理渠道|根据工单等待时间与复杂度分析客服渠道选择。|每个类别的系数是相对于参考类别。同一变量在不同类别中可能方向不同。
ordinal|电器维护等级|根据停机时长与累计负荷分析低、中、高维护等级。|类别顺序决定方向。读累计优势比前，应检查比例优势假设和类别是否足够。
poisson|工厂日均停机次数|比较相同日长内设备负荷与停机次数的关系。|指数化系数表示期望计数之比。观察窗不同时需先统一曝光口径。
negative_binomial|工单的过度离散|分析日工单次数，同一负荷下波动可能明显大于 Poisson 的预期。|读计数比和额外离散。样本量有限或离散很弱时，应比较更简单的 Poisson 模型。
viz_roc|维修告警评分|用告警评分区分随后实际发生故障和未发生故障的设备。|曲线比较各阈值下的灵敏度与假阳性率。AUC 衡量排序性能，阈值仍需结合漏报和误报成本。
""",
        "survival": """
kaplan_meier|设备质保期随访|随访尚未结束时，部分设备仍未故障，记录为右删失。|生存曲线在事件发生处下降，删失记录在其观察时间前贡献风险集。后段表中的风险集可能很小。
cox|运行负荷与故障时间|使用包含右删失的维保记录评估运行负荷与故障速率的关系。|风险比描述瞬时事件率的相对变化。先检查比例风险假设和有效事件数。
""",
        "index": """
entropy|社区服务指标赋权|比较社区服务可达性、供给和成本指标，用数据差异赋权。|数值差异较大的指标往往得到较高权重。数据变异性不能替代业务优先级。
critic|公共服务信息权重|评价社区服务时，两个覆盖指标可能表达了相似信息。|CRITIC 同时考虑变异程度和指标间相关。权重高说明在当前样本有较多区分信息。
cv_weight|小区配套差异|比较各配套指标相对于平均水平的波动程度。|变异系数是标准差与均值之比。指标应严格为正，均值过小时权重可能失衡。
topsis|社区服务提升排序|综合考虑覆盖率、可达性、服务质量与成本，比较社区表现。|贴近度越大表示更接近理想方案。变更成本方向或权重后，应比较排序是否改变。
entropy_topsis|社区资源的综合排名|先从社区指标分布估计权重，再比较综合表现。|对照熵权和贴近度一起阅读。极端值可以同时影响指标归一化、权重和排名。
grey_relation|服务设施与标杆|比较各社区服务表现和由最优指标组成的目标轮廓。|灰色关联度描述与参考序列的接近程度。改变分辨系数和权重会影响敏感性。
weighted_index|社区综合服务指数|将多个社区服务指标放到同一标准后合成指数。|按指标选择顺序设置权重。核对成本指标方向，再解释综合得分与原始指标的区别。
wsr|设施方案秩和比|不同小区设施指标的量纲差异大，试用秩排序合成分数。|用秩代替原值会减轻量纲影响，也会舍去原始差距大小。比较接近的排名时回看原表。
vikor|社区建设折中排序|多数指标表现不错的方案也可能有一项很差，需要平衡总体表现与短板。|看群体效用、最大遗憾和折中指标。改变折中系数后再比较方案排序。
obstacle|社区服务短板|希望知道哪些指标对综合表现的拖累最大。|障碍度取决于与理想值的差距和权重。先确认排名靠前的短板是否能通过实际干预改善。
coordination|交通和公共服务协调|从两个已放在相同尺度的子系统分数考察同步发展程度。|同时看耦合和协调值。两个都偏低时可能仍有较高耦合，不能仅凭同步程度说发展好。
mds|社区服务模式地图|把社区多个服务指标的相似性放到二维图中。|点之间距离表示标准化指标差异。轴的名称和正负通常不能直接当成业务指标。
ahp|社区建设优先级判断|规划组逐对比较服务覆盖、无障碍与运维成本的重要程度。|先看一致性比率 CR，再解读权重。矩阵的每个判断若改变，需重新核对互反和一致性。
""",
        "series": """
adf|日客流的单位根|分析一段等间隔日客流是否存在单位根。|ADF 的零假设是存在单位根。判断时核对趋势项和有效滞后，配合时序图解释。
arima|日订单量短期预测|用历史等间隔日订单预测后续几天订单数。|看预测及区间，再检查残差是否仍有结构。改变阶数或预测跨度时按时间顺序验证。
acf_pacf|用电序列的滞后结构|了解当前负荷与过去几日是否相关，以及控制中间滞后后的直接关联。|自相关是间隔若干期的相关，偏自相关控制中间滞后。峰值可以帮助选择待检验的阶数。
kpss|设备负荷的平稳性|检验历史负荷可否视为绕固定水平或趋势波动。|KPSS 的零假设是指定形式的平稳性。它和 ADF 的零假设不同，可一起诊断。
ljung_box|时序残差检查|检查基准预测误差是否仍保留可利用的时间依赖。|逐个查看累计滞后检验，若 p 值小表示这些滞后整体存在自相关证据。
seasonal|日客流的周周期|将连续多周的日客流拆成趋势、周内规律和不规则波动。|每周期 7 个观测对应日数据的周周期。注意趋势在序列端点可能因窗口不足出现缺失。
sarima|带周周期的客流预测|用连续的日记录预测重复出现的周内客流模式。|季节周期按观测频率填写。看预测区间并对比简单的季节基线。
granger|预约量先于到店量吗|考察过去的预约量是否能改善对下一期到店量的拟合。|检查滞后和数据平稳性，读指定预测方向的检验结果。领先预测关联不能证明干预有效。
cointegration|两家门店的长期客流关系|两店客流长期上升，想看差异是否围绕稳定水平波动。|先核对各序列是否同阶单整，再读残差型协整检验。短期同步与长期均衡是不同现象。
""",
        "equity": """
gini|服务补助的分配差异|对比同一时期居民获得的非负服务补助金额。|越靠近 0 表示越均衡。先确认统计单位是居民，并保留实际的零补助记录。
theil|补助金额的集中程度|从居民补助记录了解分配不均程度。|泰尔指数在完全相等时为 0。若要解释不同社区的贡献，还需额外做组间和组内分解。
""",
        "ml": """
ml_tree|设备故障的分支规则|希望从负荷和振动数据中学习容易解释的故障判断规则。|先看测试集混淆矩阵，再检查树深度和叶节点的样本量。
ml_forest|轴承故障预警|用多棵树的综合判断预测轴承是否在下一巡检区间故障。|先看留出集指标及其基线，再检查特征重要性。调节树数和深度后保持同一随机种子比较。
ml_knn|电机故障的邻近识别|用过去读数相似的电机实例给新记录分类。|K 决定参考多少邻居。小 K 容易受局部噪声影响，改动后用同一测试集比较。
ml_nb|配电异常分类|估计传感器读数发生在两类状态下的可能性，并用于快速分类。|先读分类指标，再考虑特征的条件独立假设。直观的概率大小仍需做校准验证。
ml_svm|设备状态的间隔分类|根据多个监测特征找出可区分异常与正常的决策边界。|比较核、正则参数和测试表现。非线性核可能拟合更复杂的边界，也需要更多验证。
ml_mlp|冷机异常模式识别|尝试用小型神经网络捕捉负荷、温度和异常之间的非线性关系。|关注是否收敛及评估集表现。若复杂模型无法稳定超过基线，先简化模型。
ml_logistic|故障标记的基线预测|用简单概率模型作为设备故障预测的基线。|对照多数类与模型的指标。比较阈值时需要关注漏掉故障的代价。
ml_xgboost|制冷机异常预测|用提升树组合逐步修正异常分类的误差。|同时看学习率、迭代数与测试表现。固定留出集才能比较参数变化。
ml_gbdt|输送设备故障预测|使用逐轮拟合误差的树模型估计输送设备故障。|检查迭代数与树结构。不应反复针对同一个测试集挑选参数。
ml_adaboost|检测设备的异常标签|将多个弱分类规则组合，提高难分类样本上的表现。|关注误报和漏报，同时核查错标样本，反复加权可能放大标签噪声。
ml_extra|振动传感器的故障分类|尝试使用更随机的树分裂规则比较预测与稳定性。|控制树数和最小叶节点样本量，与随机森林在相同划分上对照。
ml_catboost|设备维保状态分类|用 CatBoost 根据数值监测记录预测故障状态。|先看留出集表现，本例使用数值特征。迭代更多并不保证评估指标提高。
ml_lightgbm|电气柜预警|尝试直方图提升树识别电气柜故障，并控制叶节点复杂度。|比较叶数、最小叶样本和测试指标，尤其注意小样本上的过拟合。
""",
    }.items()
    for row in rows.strip().splitlines()
    for key, title, question, reading in [row.split("|")]
}


def commute(kind, rng):
    mode = rng.choice(["地铁", "公交", "骑行"], 108, p=[.46, .32, .22])
    distance = rng.uniform(2, 17, len(mode))
    minutes = 8 + distance * np.select([mode == "地铁", mode == "公交"], [1.7, 2.3], default=3.1)
    minutes += rng.gamma(2.5, 2., len(mode))
    frame = pd.DataFrame({"通勤方式": mode, "单程路程（千米）": distance.round(2),
                          "单程耗时（分钟）": minutes.round(2)})
    if kind == "frequency":
        return frame[["通勤方式"]], {"variables": ["通勤方式"]}
    if kind == "crosstab":
        frame["有无迟到"] = np.where(minutes + rng.normal(0, 13, len(mode)) > 36, "有迟到", "无迟到")
        return frame, {"outcome": "有无迟到", "group": "通勤方式"}
    if kind == "viz_pareto":
        reasons = rng.choice(["等车较久", "交通拥堵", "临时改线", "出门偏晚", "天气影响"], 96,
                             p=[.39,.27,.16,.11,.07])
        return pd.DataFrame({"迟到反馈主因": reasons}), {"outcome": "迟到反馈主因"}
    if kind == "viz_pie":
        return frame[["通勤方式"]], {"outcome": "通勤方式"}
    plan = {"outcome": "单程耗时（分钟）"}
    if kind in {"classified_summary", "descriptive"}:
        plan["variables"] = ["单程耗时（分钟）", "单程路程（千米）"]
    if kind in {"correlation", "viz_scatter", "viz_bubble"}:
        plan["predictors"] = ["单程路程（千米）"]
    if "group" in METHODS[kind].roles and kind != "descriptive":
        plan["group"] = "通勤方式"
    if kind == "viz_bubble":
        frame["每周通勤天数"] = rng.integers(1, 6, len(mode))
        plan["variables"] = ["每周通勤天数"]
    return frame, plan


def trial(kind, rng):
    levels = {
        "anova": ("照明方案", ["冷光", "暖光", "自然光"]),
        "independent_t": ("工单界面", ["列表版", "卡片版"]),
        "nonparametric": ("包装工位", ["手工台", "半自动台", "自动台"]),
        "levene": ("工位归属", ["北区", "中区", "南区"]),
        "two_sample_ks": ("取件流程", ["普通取件", "预约取件"]),
        "permutation": ("分配界面", ["旧标签", "新标签"]),
        "tukey": ("仪表布局", ["横向布局", "纵向布局", "分区布局"]),
        "ancova": ("培训方式", ["讲解", "演示", "实操"]),
    }
    group, labels = levels.get(kind, ("照明方案", ["冷光", "暖光", "自然光"]))
    assignment = np.repeat(np.arange(len(labels)), 36)
    n = len(assignment)
    duration = 52 - 4 * assignment + rng.normal(0, 5, n)
    if kind == "nonparametric":
        duration += rng.lognormal(1.4, .65, n)
    if kind == "levene":
        duration += rng.normal(0, 4 * assignment, n)
    frame = pd.DataFrame({group: np.asarray(labels)[assignment]})
    plan = {"outcome": "完成用时（秒）", "group": group}
    if "batch" in METHODS[kind].roles and kind in {"two_way_anova", "three_way_anova"}:
        frame["上班班次"] = np.resize(["早班", "晚班"], n)
        duration += np.where(frame["上班班次"] == "晚班", assignment - 2, 0)
        plan["batch"] = "上班班次"
    if kind == "three_way_anova":
        frame["设备版本"] = np.resize(["甲版", "甲版", "乙版", "乙版"], n)
        duration += np.where(frame["设备版本"] == "乙版", 2, 0)
        plan["covariates"] = ["设备版本"]
    if kind == "ancova":
        frame["培训前从业月数"] = rng.integers(1, 30, n)
        duration -= .28 * frame["培训前从业月数"]
        plan["covariates"] = ["培训前从业月数"]
    frame[plan["outcome"]] = np.round(duration, 2)
    return frame, plan


def paired(kind, rng):
    condition, names = {
        "paired_t": ("桌面条件", ["坐姿桌", "站姿桌"]),
        "wilcoxon": ("排班表", ["旧模板", "新模板"]),
        "friedman": ("训练环节", ["基础训练", "情境训练", "综合训练"]),
        "repeated_anova": ("练习轮次", ["第1轮", "第2轮", "第3轮"]),
    }[kind]
    rounds = len(names)
    employees = 36
    elapsed = rng.normal(50, 7, (employees, 1)) - np.arange(rounds) * 4 + rng.normal(0, 4, (employees, rounds))
    frame = pd.DataFrame({"员工编号": np.repeat([f"员工{i:03d}" for i in range(1, employees+1)], rounds),
                          condition: np.tile(names, employees), "完成用时（秒）": elapsed.round(2).ravel()})
    return frame, {"outcome": "完成用时（秒）", "group": condition, "subject": "员工编号", "design": "paired"}


def scores(kind, rng):
    names = ["开始前做好准备", "任务期间保持专注", "主动向同伴提问", "课后主动复盘", "按时完成实践"]
    if kind == "rwg":
        names = ["主动分工评分", "信息共享评分", "按时协作评分"]
    factors = rng.normal(0, 1, (130, 2))
    loadings = np.array([[1,.08],[.8,.1],[.1,.9],[.15,.95],[.6,.28]])[:len(names)]
    noise = rng.normal(0, .65, (len(factors), len(names)))
    values = np.clip(np.rint(3.3 + factors @ loadings.T + noise), 1, 5).astype(int)
    plan = {"variables": names, "scale_confirmed": True}
    if kind == "rwg":
        plan["test_value"] = 5
    return pd.DataFrame(values, columns=names), plan


def flags(kind, rng):
    names = {
        "multiple_response": ["选择实验展", "选择校史馆", "选择讲座"],
        "cochran_q": ["手持机识别成功", "固定机识别成功", "双镜头识别成功"],
        "apriori": ["购买充电头", "购买数据线", "购买保护壳"],
    }[kind]
    shared = rng.uniform(0, .36, 94)
    values = rng.uniform(0, 1, (len(shared), 3)) < shared[:, None] + [.31,.5,.41]
    return pd.DataFrame(values.astype(int), columns=names), {"variables": names}


def categorical(kind, rng):
    if kind == "correspondence":
        ages = np.repeat(["青少年", "青年", "中老年"], 40)
        shift = np.repeat([0, 1, 2], 40)
        service = np.asarray(["展览", "阅读", "讲座"])[(rng.choice(3, 120, p=[.6,.25,.15])+shift)%3]
        return pd.DataFrame({"访客年龄层": ages, "优先文化服务": service}), {
            "outcome": "优先文化服务", "group": "访客年龄层"}
    if kind in {"mcnemar", "kappa"}:
        left = rng.binomial(1, .56, 94)
        right = np.where(rng.uniform(size=len(left)) < np.where(left == 1, .14, .35), 1-left, left)
        keys = ("甲筛查员判定", "乙筛查员判定") if kind == "kappa" else ("旧流程判定", "新流程判定")
        return pd.DataFrame(dict(zip(keys,[np.where(v,"合格","待处理") for v in (left,right)]))), {
            "group": keys[0], "outcome": keys[1]}
    n = 36 if kind == "fisher" else 114
    arm = np.tile([0, 1], n//2)
    factor = "诊疗班次" if kind == "medical_chi" else "管理措施"
    result = "复诊情况" if kind == "medical_chi" else "随访状态"
    frame = pd.DataFrame({factor: np.where(arm, "早班" if kind=="medical_chi" else "提醒组",
                                           "晚班" if kind=="medical_chi" else "常规组"),
                          result: np.where(rng.random(n)<.39+.31*arm, "已完成", "未完成")})
    return frame, {"group": factor, "outcome": result}


def continuous(kind, rng):
    n = 112
    if kind == "viz_wordcloud":
        return pd.DataFrame({"意见摘要": rng.choice(["延长开放", "增加座位", "改善照明", "补充插座"], n,
                                                   p=[.37,.28,.2,.15])}), {"outcome": "意见摘要"}
    if kind == "nps":
        values = np.clip(np.rint(rng.normal(7.8, 1.8, n)), 0, 10).astype(int)
        return pd.DataFrame({"推荐评分（0至10分）": values}), {"outcome": "推荐评分（0至10分）"}
    if kind == "viz_line":
        minute = np.arange(0, 150, 5)
        voltage = np.concatenate([4.2 - .003*minute, 4.2 - .0043*minute]) + rng.normal(0,.025,2*len(minute))
        frame = pd.DataFrame({"电池型号": np.repeat(["耐用型", "轻薄型"], len(minute)),
                              "放电时间（分钟）": np.tile(minute, 2), "端电压（V）": voltage.round(3)})
        return frame, {"outcome": "端电压（V）", "predictors": ["放电时间（分钟）"], "group": "电池型号"}
    if kind in {"one_sample", "sign_test", "one_wilcoxon", "runs"}:
        name, center, spread, shift = {
            "one_sample": ("包装净重（克）",500,4,1.4), "sign_test": ("车间噪声（分贝）",75,5,1.3),
            "one_wilcoxon": ("单件出库时间（秒）",35,7,3.4), "runs": ("顺序工单用时（秒）",60,6,0),
        }[kind]
        values = center + shift + spread*rng.normal(size=n)
        if kind == "runs":
            values += np.resize(np.repeat([5,-5], 8),n)
        return pd.DataFrame({name: values.round(2)}), {
            "outcome": name, **({"test_value": center} if kind != "runs" else {})}
    if kind in {"retest", "bland_altman", "icc"}:
        base = rng.normal(31 if kind!="icc" else 68, 5, n)
        names = {"retest": ["首日握力（kg）","次日握力（kg）"],
                 "bland_altman": ["台式仪读数（kg）","便携仪读数（kg）"],
                 "icc": ["甲教练技能评分","乙教练技能评分","丙教练技能评分"]}[kind]
        frame = pd.DataFrame({name: (base+rng.normal(i*.6,1.7,n)).round(2) for i, name in enumerate(names)})
        return frame, {"variables": names} if kind=="icc" else {"outcome": names[0], "predictors": [names[1]]}
    if kind in {"viz_heatmap", "viz_radar", "viz_forest"}:
        names, centers, spreads = {
            "viz_heatmap": (["棚内温度（℃）","棚内湿度（%）","照度（klx）"],[24,65,15],[2,7,4]),
            "viz_radar": (["课程内容评分","练习支持评分","课堂节奏评分","反馈质量评分"],[8.,6.8,6.7,7.3],[.8,.8,.8,.8]),
            "viz_forest": (["一线质检分","二线质检分","三线质检分"],[81,78,85],[4,6,5]),
        }[kind]
        common = rng.normal(size=n) if kind == "viz_heatmap" else np.zeros(n)
        frame = pd.DataFrame({name: (center+spread*(common*.6+rng.normal(size=n))).round(2)
                              for name, center, spread in zip(names, centers, spreads)})
        return frame, {"variables": names}
    names, center, scale = {
        "regression": (["订单行数","库区移动距离（米）","处理时间（分钟）"], [18,160,25], [4,26,4]),
        "mediation": (["练习时长（分钟）","复习次数","记忆得分"],[30,6,75],[7,1.6,5]),
        "moderation": (["培训时间（小时）","既往经验（月）","结业成绩"],[16,12,74],[4,4,5]),
        "partial_corr": (["室外温度（℃）","客房入住率（%）","空调用电量（kWh）"],[28,73,500],[3,9,50]),
        "quantile": (["候诊人数","开诊诊室数","候诊时间（分钟）"],[32,7,24],[7,1.2,4]),
        "ridge": (["日订单数","日拣货件数","运力需求（车次）"],[290,420,32],[40,60,5]),
        "lasso": (["空调运行时间（小时）","说明牌数量","日耗电量（kWh）"],[9,14,310],[2,3,36]),
        "pls": (["原料含水率（%）","原料密度（g/cm³）","成品强度（MPa）"],[12,2.4,38],[1.2,.17,3]),
        "curve": (["施肥量（kg/亩）","地块保水率（%）","亩产量（kg）"],[25,56,410],[6,9,33]),
        "ols": (["日进店客流","促销折扣率（%）","销售额（千元）"],[420,13,42],[60,3,6]),
        "robust": (["订单体积（m³）","运输距离（km）","运费（元）"],[2.6,125,300],[.62,25,48]),
        "heteroscedasticity": (["到店人数","线上订单量","销售额（千元）"],[360,80,50],[55,12,8]),
        "iv2sls": (["实际培训（小时）","随机邀请强度","技能进步分"],[12,3,19],[3,.9,4]),
        "viz_quadrant": (["重要性评分","服务响应评分","满意度评分"],[7,7,6],[.76,.7,.84]),
    }[kind]
    x, z, innovation = rng.normal(size=(3,n))
    if kind in {"ridge","pls","mediation","partial_corr"}:
        z = .75*x + .65*z
    if kind == "iv2sls":
        x = .85*z + .45*x
    y = .7*x + .25*z + .65*innovation
    if kind == "curve":
        y -= .8*x*x
    if kind == "moderation":
        y += .55*x*z
    if kind == "robust":
        y[:5] += np.array([4.,5.,5.5,6.,6.5])
    if kind in {"quantile", "heteroscedasticity"}:
        y += .35*np.exp(np.clip(x,-2,2))*innovation
    frame = pd.DataFrame({name: (base + step*value).round(3)
                          for name,base,step,value in zip(names,center,scale,(x,z,y))})
    plan = {"outcome": names[2], "predictors": names[:1]}
    if kind in {"regression","ridge","lasso","pls"}:
        plan["predictors"] = names[:2]
    if kind == "pls":
        plan["n_components"] = 1
    if kind in {"mediation","moderation","partial_corr"}:
        plan["covariates"] = [names[1]]
    if kind == "iv2sls":
        plan["instruments"] = [names[1]]
    return frame, plan


def cluster(kind, rng):
    names, center, scales = {
        "kmeans": (["每周运动频次","单次运动分钟数","静息心率"],[3.8,42,73],[1,10,5]),
        "hierarchical": (["日均进店人数","客单价（元）","周复购率（%）"],[300,75,21],[70,12,4]),
        "dbscan": (["环境温度（℃）","相对湿度（%）","颗粒物浓度（μg/m³）"],[24,64,44],[2.1,6,8]),
    }[kind]
    designed = np.array([[-1,-.9,1],[.85,.8,-.7],[.8,-1,.75]])
    values = np.repeat(designed, 32, axis=0) + rng.normal(0,.27,(96,3))
    if kind == "dbscan":
        values = np.vstack((values, [[2,2.5,2],[-2,2.5,-2]]))
    return pd.DataFrame((values*scales+center).round(2), columns=names), {"variables": names, "n_components": 3}


def model(kind, rng):
    n = 180
    x, z = rng.normal(size=(2,n))
    if kind in {"ordinal","multinomial"}:
        names = ("停机时间（小时）","累计负荷（千小时）") if kind=="ordinal" else ("工单等待（小时）","工单复杂度评分")
        outcome, levels = ("维护等级", ["低","中","高"]) if kind=="ordinal" else ("售后渠道", ["自助","电话","上门"])
        score = .74*x+.24*z+rng.normal(size=n)
        response = np.asarray(levels)[np.digitize(score,[-.60,.65])]
        plan = {"category_order": levels} if kind=="ordinal" else {}
    elif kind in {"poisson","negative_binomial"}:
        names = ("平均负荷（%）","巡检里程（千米）")
        outcome = "日停机次数" if kind=="poisson" else "当天工单数量"
        rate = np.exp(.7+.32*x+.2*z)
        response = rng.poisson(rate if kind=="poisson" else rng.gamma(1.6, rate/1.6))
        plan = {}
    else:
        names = ("告警评分","累计设备负荷（%）") if kind=="viz_roc" else ("振动幅值（mm/s）","累计设备负荷（%）")
        outcome = "告警响应状态" if kind=="probit" else "下一巡检区间故障"
        probability = 1/(1+np.exp(-(.9*x+.45*z+.28*x*z-.34)))
        response = np.where(rng.random(n) < probability, "已响应" if kind=="probit" else "故障",
                            "未响应" if kind=="probit" else "正常")
        plan = {"positive_class": "已响应" if kind=="probit" else "故障"} if "positive" in METHODS[kind].roles else {}
    if kind.startswith("ml_"):
        plan["task"] = "classification"
    predictors = list(names[:1] if kind=="viz_roc" else names)
    return pd.DataFrame({names[0]:(5+1.25*x).round(3),names[1]:(54+9*z).round(3),outcome:response}), {
        "outcome": outcome, "predictors": predictors, **plan}


def survival(kind, rng):
    load = rng.uniform(30, 83, 125)
    failure = rng.exponential(145/np.exp((load-54)/26))
    censor = rng.uniform(42, 200, len(load))
    frame = pd.DataFrame({"观察时长（天）": np.minimum(failure,censor).round(2), "观察期内故障": (failure<=censor).astype(int)})
    plan = {"time": "观察时长（天）", "event": "观察期内故障"}
    if kind == "cox":
        frame["平均负荷（%）"] = load.round(2)
        plan["predictors"] = ["平均负荷（%）"]
    return frame, plan


def index(kind, rng):
    names = ["服务覆盖率（%）","无障碍可达率（%）","服务质量评分","每户运维成本（元）"]
    if kind == "ahp":
        weights = rng.lognormal(0,.75,3)
        names = ["服务覆盖","无障碍","运维成本"]
        matrix = weights[:,None]/weights[None,:]
        frame = pd.DataFrame(matrix, columns=names)
        frame.insert(0,"比较指标", names)
        return frame, {"variables": names}
    if kind == "coordination":
        names = ["交通便利程度（0至1）","公共服务成熟度（0至1）"]
        values = rng.uniform(.22,.98,(24,2))
    else:
        values = rng.uniform(.12,1,(24,4))*[41,52,36,175]+[49,35,47,28]
    frame = pd.DataFrame(values.round(3), columns=names)
    frame.insert(0,"社区编号", [f"社区{i:02d}" for i in range(1,len(frame)+1)])
    plan = {"variables": names}
    if "costs" in METHODS[kind].roles:
        plan["cost_variables"] = [names[-1]]
    return frame, plan


def series(kind, rng):
    n = 104
    time = np.arange(n)
    innovation = rng.normal(0, 4, n)
    process = innovation.copy()
    for i in range(1,n):
        process[i] += .63*process[i-1]
    values = 95 + process
    name = {
        "adf":"到店人数","arima":"订单量","acf_pacf":"电力负荷（kWh）","kpss":"设备电力负荷（kWh）",
        "ljung_box":"基准预测残差（单）","seasonal":"日客流量","sarima":"当日到店量",
        "granger":"到店量","cointegration":"甲门店客流量",
    }[kind]
    plan = {"time": "观测日序号", "outcome": name}
    extra = {}
    if kind in {"seasonal", "sarima"}:
        values += .16*time + 8*np.sin(2*np.pi*time/7)
        plan["season"] = 7
    if kind == "ljung_box":
        values = process
    if kind == "granger":
        extra["预约量"] = (80 + process).round(3)
        values = 110 + np.roll(process,1)*.69 + rng.normal(0,2,n)
    if kind == "cointegration":
        common = np.cumsum(1.1+innovation)
        extra["乙门店客流量"] = (108 + common + rng.normal(0,3,n)).round(3)
        values = 95 + .85*common + rng.normal(0,3,n)
    if extra:
        plan["predictors"] = list(extra)
    if kind in {"adf", "arima", "seasonal", "sarima", "granger", "cointegration"}:
        values = np.rint(values).astype(int)
        extra = {column: np.rint(data).astype(int) for column, data in extra.items()}
    return pd.DataFrame({"观测日序号": time+1, name: values.round(3), **extra}), plan


def equity(_kind, rng):
    values = np.where(rng.random(102)<.12,0, rng.lognormal(6,.66,102)).round(2)
    return pd.DataFrame({"居民编号":[f"居民{i:03d}" for i in range(1,103)], "同期补助（元）":values}), {
        "outcome": "同期补助（元）"}


GENERATORS = {f.__name__: f for f in (commute, trial, paired, scores, flags, categorical, continuous,
                                      cluster, model, survival, index, series, equity)}
GENERATORS["ml"] = model

OBSERVATIONS = {
    "commute": "每行是一位员工的一次通勤记录。",
    "trial": "每行是一位参与者在获分配条件下完成一次任务的记录。",
    "paired": "每行是一位员工在一个条件下的记录。员工编号重复表示同一个人。",
    "scores": "每行是一位评分者，每题 1–5 分，分数越高表示越符合描述。",
    "flags": "每行是一人或一个购物篮。1 表示选中、成功或购买，0 表示未发生。",
    "categorical": "每行是一位参与者或一份被评定的材料。相同的类别组合可以出现在多位参与者中。",
    "continuous": "每行是一条观测。在变量表核对列名和单位。",
    "cluster": "每行是一个待分组的对象。各指标单位不同，计算前会标准化。",
    "model": "每行是同一观测单位下的一组特征及其实际结果。",
    "survival": "每行是一台设备。观察时长截至故障发生或停止随访，以先到者为准。",
    "index": "每行是一个评价对象。各列指标单位和评价方向见变量表与推荐配置。",
    "series": "每行是一天的汇总值。观测日序号每行加 1，一天只有一条记录。",
    "equity": "每行是一位居民。金额为 0 表示该时期没有获得补助。",
    "ml": "每行是一条巡检记录。特征来自本次巡检，标签来自后续巡检区间。",
}


REGRESSION_CASES = {
    "ml_tree": ("机床", "下次巡检振动（mm/s）", "挑选一条预测记录，观察按负荷和当前振动逐次分支后，叶节点如何给出数值预测。"),
    "ml_forest": ("轴承", "下次巡检振动（mm/s）", "每棵树给出一个连续读数，再用多棵树的平均值预测下次振动。"),
    "ml_knn": ("电机", "下次巡检振动（mm/s）", "近邻提供的是振动实测值。调大 K 会让预测更平滑，也可能漏掉少见的尖峰。"),
    "ml_svm": ("输风机", "下次巡检温升（℃）", "回归模型拟合连续温升。核与 C 控制曲线弯曲程度及偏差惩罚。"),
    "ml_mlp": ("冷机", "下次巡检温升（℃）", "隐层可以拟合负荷和当前振动的非线性关系，训练后用留出集检验。"),
    "ml_xgboost": ("制冷机", "下次巡检温升（℃）", "每轮树修正上轮留下的数值误差，用测试误差评估改进幅度。"),
    "ml_gbdt": ("输送机", "下次巡检振动（mm/s）", "累加多轮回归树的修正量，观察树深和学习率对误差的影响。"),
    "ml_adaboost": ("检测机", "下次巡检振动（mm/s）", "重点学习难预测的训练记录，留意大误差是否来自少数样本。"),
    "ml_extra": ("主轴", "下次巡检振动（mm/s）", "随机选择分裂阈值后汇总多棵树的数值预测，比较随机化下的测试误差。"),
    "ml_catboost": ("循环泵", "下次巡检温升（℃）", "用提升树估计连续温升，并用独立测试样本核对误差。"),
    "ml_lightgbm": ("电气柜", "下次巡检温升（℃）", "通过限制叶数和叶内样本量控制拟合程度，用测试误差评价数值预测。"),
}


def regression_case(kind):
    equipment, outcome, explanation = REGRESSION_CASES[kind]
    title = f"{equipment}下次巡检读数预测"
    scenario = f"用当前「振动幅值（mm/s）」和「累计设备负荷（%）」预测「{outcome}」，便于安排后续巡检。"
    class_data, class_plan = model(kind, np.random.default_rng(crc32(kind.encode("ascii"))))
    fields = class_plan["predictors"]
    frame = class_data[fields].copy()
    vibration = frame[fields[0]]
    load = (frame[fields[1]] - 54) / 9
    noise = np.random.default_rng(crc32(f"{kind}:regression".encode("ascii"))).normal(0, .48, len(frame))
    response = .8 * vibration + .55 * load + .21 * load ** 2 + noise
    if outcome.endswith("（℃）"):
        response = 19 + 3.4 * response
    frame[outcome] = response.clip(lower=.1).round(3)
    plan = {"outcome": outcome, "predictors": fields, "task": "regression"}
    return title, scenario, explanation, frame, plan


def make_lesson(kind, task="classification"):
    from .special_catalog import SPECIAL
    if kind in SPECIAL:
        from .special_lessons import make_special_lesson
        return make_special_lesson(kind)
    family, title, scenario, reading = GUIDES[kind]
    if task == "regression" and kind in REGRESSION_CASES:
        title, scenario, reading, frame, fields = regression_case(kind)
    else:
        frame, fields = GENERATORS[family](kind, np.random.default_rng(crc32(kind.encode("ascii"))))
    outcome = fields.pop("outcome", "")
    if fields.get("variables") and (kind in SUMMARY_METHODS or not needs_outcome(kind)):
        outcome = fields["variables"][0]
    defaults = {"design": "independent", "duplicates_acknowledged": True, "question": scenario}
    plan = AnalysisPlan(kind=kind, outcome=outcome, **(defaults | fields))
    previous = {}
    for column in frame:
        if column.endswith("编号"):
            previous[column] = {"level": "标识", "level_manual": True}
        elif kind == "viz_wordcloud":
            previous[column] = {"level": "文本", "answer_kind": "开放题", "level_manual": True, "answer_kind_manual": True}
        elif column == "维护等级":
            previous[column] = {"level": "定序", "answer_kind": "单选", "level_manual": True, "answer_kind_manual": True}
        elif family == "scores":
            previous[column] = {"level": "定序", "answer_kind": "单选", "level_manual": True, "answer_kind_manual": True}
        elif pd.api.types.is_numeric_dtype(frame[column]) and frame[column].nunique() > 2:
            previous[column] = {"level": "连续", "answer_kind": "单值", "level_manual": True, "answer_kind_manual": True}
        if column.endswith("）") and "（" in column and "至" not in column:
            previous.setdefault(column, {})["unit"] = column.rsplit("（", 1)[1][:-1]
    book = infer_dictionary(frame, previous)
    for column, info in book.items():
        info["label"] = column
        if column.startswith(("选择", "购买")) or column.endswith("识别成功"):
            info["value_labels"] = {"0": "否", "1": "是"}
        if column == "观察期内故障":
            info["value_labels"] = {"0": "右删失", "1": "故障事件"}
    observation = OBSERVATIONS[family]
    if kind == "ahp":
        observation = "每行和每列都是一个待比较的指标。单元格表示行指标相对列指标的重要程度。"
    elif kind == "viz_pareto":
        observation = "每行是一条迟到反馈，保留反馈者选择的主要原因。"
    elif kind == "viz_forest":
        observation = "每列是一条独立生产线的样本。各线按样本位置对齐，同行不代表同一件产品。"
    if plan.task == "regression":
        observation = "每行是一条巡检记录。输入取本次巡检的读数，连续结果取下一次巡检的实测值。"
    return Lesson(title, scenario, observation, reading, frame, book, plan)
