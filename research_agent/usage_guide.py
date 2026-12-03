"""Illustrated help for the desktop workflows."""
from pathlib import Path
from shutil import copyfile

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QLabel, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from .welcome import label


ASSETS = Path(__file__).with_name("guide_assets")
DEMO_FILE = "社区图书馆借阅调查.csv"
FIGURE_KEYS = {
    "home": "① 首页入口　② 数据集仓库　③ 使用说明",
    "windows": "① 返回首页　② 已打开窗口的菜单　③ 关闭窗口",
    "model": "① 模型服务　② 模型名称　③ 验证连接",
    "consent": "① 取消调用，当前数据留在本机",
    "warehouse": "① 生成数据集　② 当前数据集的操作",
    "history": "① 历史记录分类，可切换生成记录与执行记录",
    "prepare": "① 已导入的文件　② 生成处理方案",
    "variables": "① 变量列表与字段设置　② 定义新变量",
    "save": "① 对照前后与查阅变量字典　② 选择样本类型　③ 保存",
    "explore": "① 探索页签　② 本机生成或模型复核入口",
    "review": "① 待处理的依据　② 保留本机结果",
    "direction": "① 认可依据和临时站　② 生成方向　③ 生成分析方案",
    "plan": "① 方案详情　② 采用方案",
    "manual": "① 生成记录　② 选中的分析变量　③ 本次计算输出",
    "queue": "① 执行记录　② 当前步骤的操作　③ 计算最终结果",
    "report": "① 报告导出　② 切换概述、明细表与图表",
    "lesson": "① 方法搜索与分类　② 案例引导及案例数据",
    "lesson-run": "① 结果解读、统计表、图表与复现代码",
    "settings": "① 调整后续图表的颜色与样式",
}

# Each heading is followed by the steps and an illustration from the demo session.
CHAPTERS = (
    ("首页与窗口", (
        ("从首页开始", "home",
         "首次启动会显示<b>模型配置</b>和<b>数据集仓库</b>。再次启动会进入首页。点击卡片打开对应窗口，也可以从顶部窗口管理打开。"
         "<br><br>本说明用虚构的<strong>社区图书馆借阅调查</strong>贯穿数据处理和数据分析。每行代表一个独立受访者，包含到馆方式、借阅册数、停留时间等字段。点击下方按钮保存示范 CSV。"),
        ("在窗口之间切换", "windows",
         "左上角的<strong>房子</strong>回到首页，当前窗口留在后台。顶部窗口菜单可显示、最小化、全屏或关闭各窗口。窗口标题栏也有相应按钮。"
         "<br><br>关闭最后一个可见窗口会回到首页。打开多个窗口时，点击<strong>自动排版</strong>可重新排列。关闭正在编辑的窗口前，先保存需要保留的修改。"),
    )),
    ("模型配置", (
        ("新增、验证和保存", "model",
         "点击<strong>新增模型</strong>。选服务后核对协议、API 地址和模型名称，这三项以服务商提供的配置为准。显示名称可选，建议用来区分不同模型。填入 API 密钥后点击<strong>验证连接</strong>，验证成功再保存。"
         "<br><br>上方下拉框可切换已保存的模型。可逐个新增多套配置，也可删除不用的配置。密钥只保留在当前会话，重启后按提示重新填写。图中填写的是虚构示例，连接验证需使用自己的账户。"),
        ("在需要时调用模型", "consent",
         "支持模型的按钮会展开<strong>本机处理</strong>和已保存的模型选项。数据处理可用模型提出字段建议，初步探索可用模型复核依据，确定方案时可用模型拟定分析步骤，计算后可用模型解读结果。"
         "<br><br>确认弹窗会说明该次调用发送哪些信息。选择<strong>否</strong>可取消调用。示范使用本机生成统计结果，授权画面在发送请求前截取。"),
    )),
    ("数据集仓库", (
        ("从一份文件建立数据集", "warehouse",
         "点击<strong>生成数据集</strong>进入导入流程。保存后，展开仓库中的数据集可打开、编辑、分析、导出或查看历史。名称旁的铅笔用于重命名。"
         "<br><br>打开后可切换<strong>数据表、变量表、原始数据</strong>。数据表按列浏览实际取值，变量表用来查类型和编码，原始数据保留导入时的记录。"),
        ("回看修改和计算", "history",
         "点击数据集的<strong>历史记录</strong>。活动时间线可按类别筛选；「数据处理」可回看版本、操作和各版本的结果数据；「数据分析」可打开正式报告。"
         "<br><br>「生成记录」汇总自主分析的试算，「执行记录」汇总清单里的单步预览。选中一条后可打开当时的表格、图表、解读及代码。仓库右上角的<strong>回收站</strong>可恢复已删除的数据集。"),
    )),
    ("数据处理", (
        ("1. 数据准备", "prepare",
         "导入示范 CSV。实际工作中也可导入工作簿及受支持的统计数据文件；工作簿有多张表时，选择要分析的工作表。核对文件名、行数和列数后，打开<strong>生成处理方案</strong>菜单并选择本机或模型。"),
        ("2. 检查变量表", "variables",
         "展开变量核对实际取值，点击<strong>判断详情</strong>查看判定依据。示范中「到馆方式」用定类，「借阅册数」用数值。遇到「待确认」，应查原始含义后填写分析变量名和类型。"
         "<br><br>勾选变量可批量处理。用<strong>定义新变量</strong>做缺失标记、重编码或按列计算，完成后在「处理步骤」检查顺序。长按原变量名可拖动调整列顺序。移入回收站的变量可恢复。"),
        ("3. 更正某一笔取值", "cell",
         "切到<strong>数据表</strong>，双击单元格。在示范数据中将首行的「停留分钟」改为 <b>45</b>。空白表示缺失；若已启用「查看编码」，编码变量应填写有效编码。"
         "<br><br>确认后修改进入「处理步骤」，可以移除该步骤撤销。原始文件仍保留导入时的内容。"),
        ("4. 预览并保存", "save",
         "在<strong>预览保存</strong>核对处理前后数据与变量字典。示范中每人一条、彼此独立，选「独立样本」。同一对象在不同条件或时间反复测量时，按研究设计选「配对/重复测量」。"
         "<br><br>确认名称后保存到仓库。编辑已有数据集时，可修改样本类型，再选择更新原数据集或另存为新数据集。"),
    )),
    ("数据分析", (
        ("1. 初步探索与复核", "explore",
         "从仓库展开示范数据集，点击<strong>分析</strong>。先看数据质量、变量分布与变量关系，再点击右侧编号看对应图。发现缺失或重复记录时可以返回编辑；先核实原因，再决定是否修改。"
         ),
        ("复核模型指出的问题", "review",
         "从「生成初步探索」选择模型后，<strong>待复核单</strong>会显示需要判断的依据。点选一条可对照本机结果、模型判断及可用的复算结果。可定位原文、编辑模型判断、保留本机结果、采用有效复算或撤下依据。勾选多条后可批量处理，也能按复算状态筛选。"
         "<br><br>图中使用模拟回复展示满意度缺失的复核过程。复核决定影响后续引用，修改实际数据须返回编辑。"),
        ("2. 定义研究问题", "direction",
         "在<strong>确定方案 → 生成方案 → 研究设计</strong>查看认可依据。被撤下的依据在临时站，可恢复。可双击依据定位原文，也可以自行新增依据。"
         "<br><br>生成研究方向后，应把想回答的问题<strong>添加为研究方向</strong>。示范直接添加「比较不同到馆方式的借阅册数差异」。可添加多项并逐项编辑。留空时生成方案会从数据与认可依据提出可行任务。"),
        ("3. 检查并采用方案", "plan",
         "点击<strong>生成分析方案</strong>并选择本机或已配置模型。到「方案详情」检查每步拟解决的问题、方法来源、变量角色、参数和前提。留意哪些问题尚缺样本、字段或其他设计条件。"
         "<br><br>点击「采用方案」将步骤加入清单。若希望自行配置，可点「自行设定」进入自主分析。已采用的方案也可补充自主分析步骤。"),
        ("4. 自主分析与试算", "manual",
         "用搜索框找「描述」或展开分析类别。选择方法后，按标注填写必选项；「更多参数设置」中可调整该方法支持的参数。与样本类型冲突的方法会置灰，点击可查看原因。"
         "<br><br>示范选择「借阅册数」「停留分钟」两个数值变量后试算。查看统计表、图表和 Python / R 执行代码；用「生成记录」回看试算。需要写入正式报告时，把配置加入执行清单。"),
        ("5. 执行清单与临时结果", "queue",
         "点击清单中的步骤查看参数，可<strong>执行选中步骤</strong>预览、载入自主分析修改或移除该项。执行记录可重开单步结果。长按拖动步骤会改变执行和报告顺序。"
         "<br><br>核对清单、研究设计及待核实事项后勾选确认，再点击<strong>计算最终结果</strong>。选择模型时，统计计算仍在本机运行，随后生成模型解读。"),
        ("6. 阅读和交付结果", "report",
         "按步骤查看<strong>研究概述</strong>、统计表和图表。先核对纳入与排除，再结合效果大小、区间和样本限制解释结果。模型复核可从「复核结论」单独发起。"
         "<br><br>「导出报告」提供 HTML、PDF、Word 和完整复现包。需要让别人重跑时，选择复现包并检查是否适合共享其中的数据。也可打开结果文件夹查看生成内容。"),
    )),
    ("方法演绎", (
        ("选方法、看案例、设参数", "lesson",
         "按方法名搜索或展开分类。在「案例引导」看适用场景、参数为何这样设、要读哪些输出。数据表显示模拟数据，变量表解释字段和单位。"
         "<br><br>示范选择「可视化 → 直方图」，调整箱数后运行，观察分箱改变时图形细节如何变化。支持多种任务的算法可切换案例，例如随机森林的分类和回归。"),
        ("解读输出并在外部实践", "lesson-run",
         "在「运行结果」查看结果解读、表格及图形。直方图应结合样本数、取值单位和分箱读分布，不能由峰形直接判断成因。"
         "<br><br>进入「Python / R」复制代码或导出练习包。将包解压后按脚本开头安装实际用到的依赖，核对数据路径和列名，再在自己的环境运行。R 脚本如果标注使用 reticulate，也需配置相应 Python 环境。"),
    )),
    ("其他说明", (
        ("外观、引导和运行状态", "settings",
         "右上角<strong>设置</strong>可调整主题、全局字体大小、图表颜色和绘图样式。按钮角上的灯泡标示当前可用的下一步或待完成的必选项。"
         "<br><br>同一次窗口中，未填写的可选内容会在首次进入对应下一步时提示；提前输入会跳过提醒。处理进度为估计值，成功后会显示 100%。"),
        ("数据保密与复现", None,
         "真实数据先按授权与用途检查字段。使用外部模型前，尤其要核对发送范围中是否含真实字段名、自定义依据或研究方向里的敏感内容。对外分享前，也要检查报告、截图和复现包中的明细及本地路径。"
         "<br><br>复算时保存数据版本、变量字典、纳入规则、参数和随机种子。执行代码以计算时的输入和字段为准；打开旧记录后，用当时的数据版本复现。图中人员与数据均为虚构示范。"),
    )),
)


class GuideFigure(QLabel):
    def __init__(self, filename, description):
        super().__init__()
        self.original = QPixmap(str(ASSETS / f"{filename}.png"))
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(description)
        if self.original.isNull():
            self.setText("插图未载入")
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip("点击查看原尺寸插图")

    def resizeEvent(self, event):
        if not self.original.isNull():
            width = min(event.size().width(), self.original.width(), 1080)
            if width > 0:
                photo = self.original.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
                self.setPixmap(photo)
                self.setFixedHeight(photo.height())
        super().resizeEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self.original.isNull():
            dialog = QDialog(self)
            dialog.setWindowTitle(self.accessibleName())
            layout = QVBoxLayout(dialog)
            scroll = QScrollArea()
            picture = QLabel()
            picture.setPixmap(self.original)
            scroll.setWidget(picture)
            layout.addWidget(scroll)
            screen = dialog.screen().availableGeometry().size()
            dialog.resize(min(screen.width() - 60, self.original.width() + 42),
                          min(screen.height() - 85, self.original.height() + 48))
            dialog.exec()
        super().mouseReleaseEvent(event)


class GuidePanel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(label("使用说明", "title"))
        tabs = QTabWidget()
        tabs.setUsesScrollButtons(True)
        layout.addWidget(tabs, 1)
        for title, sections in CHAPTERS:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            chapter = QWidget()
            chapter.setObjectName("guideSection")
            content = QVBoxLayout(chapter)
            content.setContentsMargins(20, 18, 20, 20)
            content.setSpacing(10)
            for index, (heading, figure, instructions) in enumerate(sections):
                if index:
                    content.addSpacing(14)
                content.addWidget(label(heading, "homeTileTitle", wrap=True))
                paragraph = label(instructions, "guideText", wrap=True)
                paragraph.setTextFormat(Qt.TextFormat.RichText)
                paragraph.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                content.addWidget(paragraph)
                if figure == "home":
                    download = QPushButton("保存示范数据")
                    download.clicked.connect(self.save_demo_file)
                    content.addWidget(download, alignment=Qt.AlignmentFlag.AlignLeft)
                if figure:
                    content.addWidget(GuideFigure(figure, heading))
                    if figure in FIGURE_KEYS:
                        content.addWidget(label(FIGURE_KEYS[figure], "muted", wrap=True))
            content.addStretch(1)
            scroll.setWidget(chapter)
            tabs.addTab(scroll, title)

    def save_demo_file(self):
        filename, _ = QFileDialog.getSaveFileName(self, "保存示范数据", DEMO_FILE, "CSV (*.csv)")
        if filename:
            try:
                copyfile(ASSETS / DEMO_FILE, filename)
            except OSError as exc:
                QMessageBox.warning(self, "保存失败", str(exc))
