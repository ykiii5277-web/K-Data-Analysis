"""Progressive native preprocessing and immutable, named dataset snapshots."""
import copy
import json
from pathlib import Path
import pandas as pd
from PySide6.QtCore import QMimeData, QModelIndex, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QCursor, QDrag, QFont, QPainter, QPen
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QStackedWidget,
    QTableWidget,QTableWidgetItem,QLineEdit,QTextBrowser,QTabWidget,QListWidget,QAbstractItemView,
    QScrollArea,QGroupBox,QCheckBox,QHeaderView,QStyle,QMenu,QTreeWidget,QTreeWidgetItem,QInputDialog)
from .workspace import Workspace
from .flow_guidance import guide_button
from .plan_draft import PlanDraft,COLUMN_ACTIONS,STRUCTURAL_ACTIONS
from .preprocessing import CleaningAction,suggest_cleaning,short_name
from .preprocessing_context import PENDING_NAME,pending_name
from .variable_info import TYPE_LABELS,VARIABLE_TYPES,STORAGE_LABELS,storage_type,dictionary_frame,multiselect_summary
from .transformations import OPERATIONS,ACTION_LABELS,WHOLE_ACTIONS,TABLE_OPERATIONS,column_matches_operation
from .data import profile_data
from .desktop_controls import CenteredCheckDelegate,ChoiceBox,FilteredTabs,LinkedVariables,ProcessingMenu,VariableFilters,type_choice,type_icon,update_step_button
from .survey import MULTI_SEPARATOR,batch_actions,batch_fields,labeled_frame,preview_answers
from .batch_encoding import model_batch_actions
from .discovery import review_variable_creation


ROW_OPERATIONS={"filter_range","deduplicate"}
INSPECTIONS={"quality","multi_summary"}
IMPLICIT_OUTPUTS={"multiselect","onehot","flag_missing","flag_iqr","flag_duration","flag_row_missing"}
NO_PARAMETERS={"copy","short_name","rename","category_encode","onehot","standardize","minmax","log","sqrt",
               "fill_mean","fill_median","fill_mode","flag_missing","flag_iqr","trim","numeric","duration","text",
               "derive_sum","derive_mean","derive_difference","derive_ratio","derive_count","deduplicate",*INSPECTIONS}


def readonly(text):
    item=QTableWidgetItem(str(text));item.setToolTip(str(text));item.setFlags(item.flags()&~Qt.ItemFlag.ItemIsEditable)
    return item


class VariableNameItem(QTableWidgetItem):
    def data(self, role):
        if pending_name(super().data(Qt.ItemDataRole.EditRole) or ""):
            if role == Qt.ItemDataRole.DisplayRole:
                return PENDING_NAME
            if role == Qt.ItemDataRole.FontRole:
                font = QFont()
                font.setBold(True)
                return font
            if role == Qt.ItemDataRole.ToolTipRole:
                return "请双击此处输入分析变量名。"
        return super().data(role)


class VariableOrderTable(QTableWidget):
    move_variable = Signal(str, str, bool)

    def __init__(self):
        super().__init__(0, 5)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self._drag_row = None
        self._drop_y = None
        self._scroll_drag = QTimer(self, interval=45)
        self._scroll_drag.timeout.connect(self.scroll_drag)

    def mousePressEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        self._drag_row = (item.data(Qt.ItemDataRole.UserRole) if item and item.column() == 1
                          and event.button() == Qt.MouseButton.LeftButton else None)
        super().mousePressEvent(event)

    def startDrag(self, _actions):
        if not self._drag_row:
            return
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData("application/x-research-agent-variable", b"1")
        drag.setMimeData(mime)
        self._scroll_drag.start()
        try:
            drag.exec(Qt.DropAction.MoveAction)
        finally:
            self._scroll_drag.stop()
            self._drop_y = self._drag_row = None
            self.viewport().update()

    def dragEnterEvent(self, event):
        if event.source() is self and self._drag_row:
            event.acceptProposedAction()
        else:
            event.ignore()

    def drop_target(self, y):
        row = self.rowAt(int(y))
        if row < 0:
            row = self.rowCount() - 1
        while row >= 0:
            item = self.item(row, 1)
            if not self.isRowHidden(row) and item and (ref := item.data(Qt.ItemDataRole.UserRole)):
                top, height = self.rowViewportPosition(row), self.rowHeight(row)
                after = y >= top + height / 2
                return ref, after, top + height if after else top
            row -= 1
        return None, False, None

    def dragMoveEvent(self, event):
        if event.source() is not self:
            event.ignore()
            return
        target, _, self._drop_y = self.drop_target(event.position().y())
        self.viewport().update()
        event.acceptProposedAction() if target else event.ignore()

    def dragLeaveEvent(self, event):
        self._drop_y = None
        self.viewport().update()
        event.accept()

    def scroll_drag(self):
        point = self.viewport().mapFromGlobal(QCursor.pos())
        if not self.viewport().rect().contains(point):
            return
        bar = self.verticalScrollBar()
        if point.y() < 18:
            bar.setValue(bar.value() - bar.singleStep())
        elif point.y() >= self.viewport().height() - 18:
            bar.setValue(bar.value() + bar.singleStep())
        _, _, self._drop_y = self.drop_target(point.y())
        self.viewport().update()

    def dropEvent(self, event):
        if event.source() is self and self._drag_row:
            target, after, _ = self.drop_target(event.position().y())
            if target:
                event.acceptProposedAction()
                self.move_variable.emit(self._drag_row, target, after)
                return
        event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._drop_y is not None:
            with QPainter(self.viewport()) as painter:
                painter.setPen(QPen(self.palette().highlight().color(), 2))
                painter.drawLine(0, self._drop_y, self.viewport().width(), self._drop_y)


def answer_panel(series,info):
    from .desktop import table

    answers,limited=preview_answers(series,info)
    if info["variable_type"] in {"nominal","ordinal","binary","multiple"}:
        frame=pd.DataFrame(answers,columns=["选项","编码","记录数"])
        if not frame["编码"].ne("").any():frame=frame.drop(columns="编码")
        summary=f"{len(frame):,} 项 · 选项分布"
    else:
        frame=pd.DataFrame({"取值":[value for value,_,_ in answers]})
        summary="前 10 条非空记录" if limited else f"{len(frame)} 条非空记录"
    panel=QWidget();layout=QVBoxLayout(panel)
    layout.setContentsMargins(16,6,16,8)
    layout.addWidget(QLabel(summary))
    view=table(frame);view.setMinimumHeight(60)
    view.horizontalHeader().setStretchLastSection(True)
    view.horizontalHeader().setFixedHeight(28)
    view.verticalHeader().setDefaultSectionSize(26)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    view.setColumnWidth(0,400)
    layout.addWidget(view,1)
    height=min(270,max(110,75+len(frame)*27))
    return panel,height


class PreprocessingFlowMixin:
    def build_preprocessing(self):
        from .desktop import page,button,processing_button,configure_grid,table
        self.draft=Workspace();self.plans={};self._draft_epoch=0;self._analysis_epoch=0
        self.active_dataset_info=None;self.draft_info=None;self.saved_preview_id=None;self._preview=None
        self._filling_plan=False
        self._visible_refs=();self._table_plan=None
        self._selected_ref=None;self._expanded_ref=None;self._expanded_row=None;self._linking_views=False
        self._editor_frame=None;self._editor_refs={};self._editor_book={}
        self._recycled_fields=[];self._recycle_items={};self._recycle_inputs={};self._step_refs=[]
        self._picker_rows={};self._picker_inputs={};self._picker_matches={};self._chosen_refs=[]
        self._projection_error="";self._custom_kind=None
        w,outer=page("数据处理")
        steps=QHBoxLayout();steps.setSpacing(8);self.step_buttons=[]
        for index,name in enumerate(("数据准备","编辑数据","预览保存")):
            step=button(name,lambda _,i=index:self.navigate_stage(i));step.setFixedHeight(34)
            self.step_buttons.append(step);steps.addWidget(step,1)
        outer.addLayout(steps)
        self.flow=QStackedWidget();outer.addWidget(self.flow,1)
        source=QWidget();layout=QVBoxLayout(source)
        layout.setContentsMargins(0,6,0,0);layout.setSpacing(10)
        import_card=QWidget();import_card.setObjectName("flowCard")
        import_row=QHBoxLayout(import_card);import_row.setContentsMargins(16,12,16,12)
        import_details=QVBoxLayout()
        self.import_title=QLabel("选择要导入的数据文件");self.import_title.setObjectName("sectionTitle")
        self.import_title.setTextFormat(Qt.TextFormat.PlainText);self.import_title.setWordWrap(True)
        self.import_note=QLabel("支持 Excel、CSV、TSV、TXT、SPSS、Stata 和 SAS。")
        self.import_note.setObjectName("muted");self.import_note.setWordWrap(True)
        import_details.addWidget(self.import_title);import_details.addWidget(self.import_note)
        import_row.addLayout(import_details,1)
        self.import_button=button("导入数据",self.import_data,True)
        import_row.addWidget(self.import_button)
        layout.addWidget(import_card)
        self.preparation_options=QWidget();self.preparation_options.setObjectName("flowCard")
        source_actions=QHBoxLayout(self.preparation_options);source_actions.setContentsMargins(16,12,16,12)
        source_details=QVBoxLayout()
        caption=QLabel("处理方案");caption.setObjectName("sectionTitle")
        note=QLabel("生成方案后进入编辑。本机和各模型的草稿分别保留。")
        note.setWordWrap(True);note.setObjectName("muted")
        source_details.addWidget(caption);source_details.addWidget(note)
        source_actions.addLayout(source_details,1)
        self.generate_button=processing_button("生成方案",self.host.model,self.generate_proposal,
                                               lambda config:self.generate_proposal(config=config),True)
        source_actions.addWidget(self.generate_button)
        self.resume_plan_button=button("继续编辑",self.return_to_editor)
        self.resume_plan_button.setEnabled(False);self.resume_plan_button.hide()
        source_actions.addWidget(self.resume_plan_button)
        self.preparation_options.hide()
        layout.addWidget(self.preparation_options);layout.addStretch()
        self.flow.addWidget(source)
        edit=QWidget();layout=QVBoxLayout(edit);layout.setContentsMargins(0,6,0,6);layout.setSpacing(10);bar=QHBoxLayout()
        self.plan_choice=ChoiceBox();self.plan_choice.currentIndexChanged.connect(self.choose_proposal)
        self.plan_choice.setMinimumWidth(180);self.plan_choice.setMaximumWidth(480)
        bar.addWidget(QLabel("当前方案"));bar.addWidget(self.plan_choice,1)
        self.batch_button=button("批量处理",lambda:None)
        menu=QMenu(self.batch_button)
        self.batch_select=menu.addAction("全选",self.toggle_batch_selection)
        self.batch_select.setToolTip("对当前方案全部变量操作，包括搜索或筛选隐藏的变量。")
        self.batch_delete=menu.addAction("删除",self.recycle_selected_variables)
        self.batch_encoding_menu=ProcessingMenu(menu,self.host.model,self.queue_survey_batch,
                                                 lambda config:self.queue_survey_batch(config=config))
        self.batch_encoding_menu.setTitle("编码")
        self.batch_encode=menu.addMenu(self.batch_encoding_menu)
        self.batch_button.setMenu(menu)
        bar.addWidget(self.batch_button)
        self.custom_toggle=button("定义新变量",lambda:None)
        self.custom_toggle.setCheckable(True)
        bar.addWidget(self.custom_toggle);bar.addStretch(1);layout.addLayout(bar)
        self.editor_filters=VariableFilters()
        self.editor_tabs=FilteredTabs(self.editor_filters)
        self.editor_tabs.setMinimumHeight(330)
        layout.addWidget(self.editor_tabs,1)
        self.proposal_table=VariableOrderTable()
        self.proposal_table.move_variable.connect(self.reorder_variable)
        self.proposal_table.setToolTip("按住原变量名称拖动，可调整列顺序")
        self.proposal_table.setMinimumHeight(280)
        self.proposal_table.setHorizontalHeaderLabels(["选中","原变量","分析变量名（可改）","变量类型","判断详情"])
        self.proposal_table.horizontalHeaderItem(0).setToolTip("勾选后可批量删除或编码")
        configure_grid(self.proposal_table)
        for i,width in enumerate((52,230,180,148,96)):self.proposal_table.setColumnWidth(i,width)
        header=self.proposal_table.horizontalHeader();header.setMinimumSectionSize(48)
        for column in (1,2):header.setSectionResizeMode(column,QHeaderView.ResizeMode.Stretch)
        self.proposal_table.verticalHeader().setDefaultSectionSize(36)
        self.proposal_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.proposal_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.proposal_table.setItemDelegateForColumn(0,CenteredCheckDelegate(self.proposal_table))
        self.proposal_table.itemChanged.connect(self.plan_item_changed)
        self.proposal_table.currentCellChanged.connect(self.editor_variable_changed)
        self.proposal_table.cellClicked.connect(self.editor_variable_clicked)
        self.editor_tabs.addTab(self.proposal_table,"变量表")
        data_page=QWidget();data_layout=QVBoxLayout(data_page)
        data_layout.setContentsMargins(0,5,0,0)
        self.editor_codes=QCheckBox("查看编码")
        self.editor_codes.toggled.connect(self.refresh_editor_data)
        data_layout.addWidget(self.editor_codes,0,Qt.AlignmentFlag.AlignRight)
        self.editor_data=table(pd.DataFrame(), expand_cells=False)
        self.editor_data.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.editor_data.setToolTip("双击单元格修改取值。")
        self.editor_data.doubleClicked.connect(self.edit_data_cell)
        self.editor_data.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.editor_data.horizontalHeader().setSectionsClickable(True)
        self.editor_data.horizontalHeader().sectionClicked.connect(
            lambda column:self.editor_data_selected(self.editor_data.model().index(0,column),None))
        data_layout.addWidget(self.editor_data,1)
        self.editor_tabs.addTab(data_page,"数据表")
        steps_page=QWidget();steps_layout=QVBoxLayout(steps_page)
        self.custom_queue=QListWidget();self.custom_queue.setObjectName("customQueue")
        self.custom_queue.currentRowChanged.connect(self.editor_step_selected)
        self.custom_queue.itemClicked.connect(lambda item:self.editor_step_selected(self.custom_queue.row(item)))
        steps_layout.addWidget(self.custom_queue,1)
        step_controls=QHBoxLayout();step_controls.addStretch()
        self.remove_step_button=button("移除选中步骤",self.remove_custom)
        self.remove_step_button.setEnabled(False)
        step_controls.addWidget(self.remove_step_button);steps_layout.addLayout(step_controls)
        self.editor_tabs.addTab(steps_page,"处理步骤")
        recycle_page=QWidget();recycle_layout=QVBoxLayout(recycle_page)
        recycle_layout.setContentsMargins(0,5,0,0)
        self.recycle_summary=QLabel();self.recycle_summary.setObjectName("muted")
        recycle_layout.addWidget(self.recycle_summary)
        self.recycle_tree=QTreeWidget()
        self.recycle_tree.setObjectName("variableRecycle")
        self.recycle_tree.setHeaderLabels(["变量名","变量类型"])
        self.recycle_tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.recycle_tree.setUniformRowHeights(False)
        self.recycle_tree.header().setStretchLastSection(False)
        self.recycle_tree.header().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.recycle_tree.header().setSectionResizeMode(1,QHeaderView.ResizeMode.ResizeToContents)
        self.recycle_tree.itemExpanded.connect(self.expand_recycled)
        self.recycle_tree.itemClicked.connect(self.toggle_recycled_answers)
        recycle_layout.addWidget(self.recycle_tree,1)
        self.delete_recycled_button=button("删除",self.delete_recycled_variables)
        self.delete_recycled_button.setObjectName("deleteDataset")
        self.restore_recycled_button=button("恢复",self.restore_selected_variables,True)
        self.cancel_recycled_button=button("取消",self.recycle_tree.clearSelection)
        self.recycle_tree.itemSelectionChanged.connect(self.update_recycle_selection)
        actions=QHBoxLayout()
        actions.addStretch()
        for control in (self.delete_recycled_button,self.restore_recycled_button,self.cancel_recycled_button):
            control.setEnabled(False)
            actions.addWidget(control)
        recycle_layout.addLayout(actions)
        self.editor_tabs.addTab(recycle_page,"回收站")
        self.editor_tabs.currentChanged.connect(self.editor_tab_changed)
        self.editor_filters.changed.connect(self.apply_editor_filters)
        self.detail_box=QGroupBox("判断详情");details=QVBoxLayout(self.detail_box)
        row=QHBoxLayout();self.detail_title=QLabel();self.detail_title.setWordWrap(True);row.addWidget(self.detail_title,1)
        row.addWidget(button("收起",self.detail_box.hide));details.addLayout(row)
        self.detail_text=QTextBrowser();self.detail_text.setMaximumHeight(130);details.addWidget(self.detail_text)
        self.detail_checks=QWidget();self.detail_check_layout=QVBoxLayout(self.detail_checks);details.addWidget(self.detail_checks)
        self.detail_box.hide();layout.addWidget(self.detail_box)
        self.custom_panel=QWidget();self.custom_panel.setObjectName("customPanel")
        custom=QVBoxLayout(self.custom_panel);custom.setContentsMargins(16,14,16,14);custom.setSpacing(10)
        header_row=QHBoxLayout()
        self.custom_field_status=QLabel();self.custom_field_status.setWordWrap(True)
        header_row.addWidget(self.custom_field_status,1)
        self.collapse_custom_button=button("收起",lambda:self.custom_toggle.setChecked(False))
        header_row.addWidget(self.collapse_custom_button)
        custom.addLayout(header_row)
        row=QHBoxLayout();self.custom_category=ChoiceBox();self.custom_category.addItems(OPERATIONS);self.custom_category.setCurrentText("生成变量")
        self.custom_operation=ChoiceBox();row.addWidget(QLabel("处理方式"));row.addWidget(self.custom_category);row.addWidget(self.custom_operation,1);custom.addLayout(row)
        picker=QHBoxLayout();self.custom_fields=self.variable_picker();self.chosen_fields=self.variable_picker()
        for grid,label,callback in [(self.custom_fields,"可选变量",self.add_custom_fields),(self.chosen_fields,"已选变量 · 按此顺序计算",self.remove_custom_fields)]:
            pane=QVBoxLayout();pane.addWidget(QLabel(label));pane.addWidget(grid);picker.addLayout(pane,1)
            grid.cellDoubleClicked.connect(lambda row,_,cb=callback:cb([row]))
            if grid is self.custom_fields:
                transfer=QVBoxLayout();transfer.addStretch()
                self.custom_add=button("添加 →",lambda:self.add_custom_fields())
                self.custom_remove=button("← 移回",lambda:self.remove_custom_fields())
                transfer.addWidget(self.custom_add);transfer.addWidget(self.custom_remove)
                transfer.addStretch();picker.addLayout(transfer)
        custom.addLayout(picker)
        self.custom_output=QLineEdit();self.custom_value=QLineEdit()
        self.custom_output_row=QWidget();row=QHBoxLayout(self.custom_output_row);row.setContentsMargins(0,0,0,0)
        row.addWidget(QLabel("新变量名称"));row.addWidget(self.custom_output,1);custom.addWidget(self.custom_output_row)
        self.custom_parameter_row=QWidget();row=QHBoxLayout(self.custom_parameter_row);row.setContentsMargins(0,0,0,0)
        row.addWidget(QLabel("处理参数"));row.addWidget(self.custom_value,1);custom.addWidget(self.custom_parameter_row)
        self.custom_help=QLabel();self.custom_help.setObjectName("muted");self.custom_help.setWordWrap(True);custom.addWidget(self.custom_help)
        row=QHBoxLayout();row.addStretch()
        self.custom_submit=processing_button("生成变量",self.host.model,self.queue_custom,
                                              lambda config:self.queue_custom(config=config),True)
        self.custom_menu=self.custom_submit.menu()
        self.custom_submit.clicked.connect(lambda:self.queue_custom() if self.custom_submit.menu() is None else None)
        row.addWidget(self.custom_submit);custom.addLayout(row)
        self.custom_panel.hide();self.custom_toggle.toggled.connect(self.custom_panel.setVisible);layout.addWidget(self.custom_panel)
        layout.addStretch(0)
        self.custom_category.currentTextChanged.connect(self.refresh_custom_operations)
        self.custom_operation.currentIndexChanged.connect(self.refresh_custom_help);self.refresh_custom_operations()
        self.custom_value.editingFinished.connect(self.render_variable_picker)
        self.edit_status=QLabel();self.edit_status.setObjectName("muted");self.edit_status.setWordWrap(True)
        edit_page=QWidget();edit_layout=QVBoxLayout(edit_page);edit_layout.setContentsMargins(0,0,0,0)
        edit_scroll=QScrollArea();edit_scroll.setWidgetResizable(True);edit_scroll.setWidget(edit);edit_layout.addWidget(edit_scroll,1)
        edit_layout.addWidget(self.edit_status)
        self.flow.addWidget(edit_page)
        preview=QWidget();layout=QVBoxLayout(preview)
        layout.setContentsMargins(0,6,0,0)
        row=QHBoxLayout()
        self.preview_summary=QLabel();self.preview_summary.setWordWrap(True);row.addWidget(self.preview_summary,1)
        self.preview_limit=QLabel("预览前 1,000 行 · 保存完整数据");self.preview_limit.setObjectName("muted")
        row.addWidget(self.preview_limit);self.preview_limit.hide()
        self.preview_codes=QCheckBox("查看编码");self.preview_codes.hide()
        self.preview_codes.toggled.connect(self.update_preview_views);row.addWidget(self.preview_codes)
        layout.addLayout(row)
        self.preview_tabs=QTabWidget();self.preview_data=table(pd.DataFrame());self.preview_before=table(pd.DataFrame())
        self.preview_book=table(pd.DataFrame())
        self.preview_link=LinkedVariables()
        self.preview_grids=(self.preview_data,self.preview_before,self.preview_book)
        self.preview_tabs.currentChanged.connect(self.restore_preview_selection)
        for view,name in zip(self.preview_grids,("处理后数据","处理前数据","变量字典")):
            self.preview_tabs.addTab(view,name)
        layout.addWidget(self.preview_tabs,1)
        save_card=QWidget();save_card.setObjectName("flowCard")
        save_layout=QVBoxLayout(save_card);save_layout.setContentsMargins(12,10,12,10);save_layout.setSpacing(7)
        row=QHBoxLayout();row.addWidget(QLabel("数据集名称"));self.dataset_name=QLineEdit();row.addWidget(self.dataset_name,1)
        self.sample_type_button=button("样本类型",lambda:None)
        sample_menu=QMenu(self.sample_type_button)
        for value,title in (("independent","独立样本"),("paired","配对/重复测量")):
            sample_menu.addAction(title,lambda checked=False,v=value:self.set_dataset_sample(v))
        self.sample_type_button.setMenu(sample_menu)
        self.dataset_sample="unknown"
        row.addWidget(self.sample_type_button)
        self.save_as_button=button("另存为新数据集",self.save_dataset_as)
        row.addWidget(self.save_as_button);self.save_as_button.hide()
        self.save_dataset_button=button("保存到数据集仓库",self.save_dataset,True)
        row.addWidget(self.save_dataset_button);save_layout.addLayout(row)
        self.dataset_name.textChanged.connect(self.preview_name_changed)
        self.save_status=QLabel();self.save_status.setObjectName("muted")
        self.save_status.setTextFormat(Qt.TextFormat.PlainText);self.save_status.setWordWrap(True)
        row=QHBoxLayout();row.addWidget(self.save_status,1)
        self.return_warehouse_button=button("返回数据集仓库",self.return_to_warehouse)
        self.use_saved_button=button("关闭处理并分析",self.use_saved_dataset,True)
        for control in (self.return_warehouse_button,self.use_saved_button):
            control.setMinimumWidth(128);row.addWidget(control)
        self.set_saved_actions(False)
        save_layout.addLayout(row);layout.addWidget(save_card)
        self.flow.addWidget(preview)
        self.stack.addWidget(w);self.set_stage(0)

    def set_dataset_sample(self,value):
        labels={"independent":"独立样本","paired":"配对/重复测量"}
        self.dataset_sample=value if value in labels else "unknown"
        prefix="修改样本类型" if self.dataset_id else "样本类型"
        self.sample_type_button.setText(f"{prefix} · {labels.get(value,'请选择')}")
        guide_button(self.sample_type_button,self.dataset_sample=="unknown")
        guide_button(self.save_dataset_button,self.dataset_sample!="unknown")
        if self._preview and not self.saved_preview_id:
            self.set_save_buttons(True)

    def set_stage(self,index):
        self.flow.setCurrentIndex(index)
        self.update_stage_buttons()

    def update_stage_buttons(self):
        index=self.flow.currentIndex()
        for i,step in enumerate(self.step_buttons):
            enabled=abs(i-index)==1 and (i==0 or bool(self.plans))
            update_step_button(step,active=i==index,available=enabled)
            guide_button(step,i==2 and index==1)
        guide_button(self.import_button, not self.draft_info)
        guide_button(self.generate_button, bool(self.draft_info))
        guide_button(self.sample_type_button, self.dataset_sample=="unknown")
        guide_button(self.save_dataset_button,self.dataset_sample!="unknown" and not self.saved_preview_id)

    def navigate_stage(self,index):
        if self.busy or not self.step_buttons[index].isEnabled():return
        if index==2:
            plan=self.current_plan()
            self.remind_once("processing-options",plan.signature()!=getattr(plan,"initial_signature",None) or any(a.selected for a in plan.optional),
                             "可选：可在编辑数据中进行批量处理、定义新变量或增加清理步骤。在保存前仍可返回编辑。")
            self.preview_dataset()
        elif index==1:self.return_to_editor()
        else:self.set_stage(index)

    def accept_data(self,frame,source,original_bytes=None,*,codebook=None,sheet=None):
        info=self.store.save_original(frame,source,original_bytes,input_only=True,codebook=codebook,sheet=sheet)
        self.suggested_name=self.store.unique_name(Path(source).stem)
        self.begin_draft(info["id"])
        self.host.rename_processing_panel(self,self.suggested_name)

    def begin_draft(self,identifier):
        draft,info=self.store.load(identifier)
        self._draft_active=draft.data
        draft.data,draft.codebook=draft.editor_source()
        self.draft,self.draft_info=draft,info;self._draft_epoch+=1
        self.plans={};self.plan_choice.clear();self._preview=None;self.saved_preview_id=None
        self._selected_ref=None;self._table_plan=None
        self._chosen_refs=[];self._field_projection=None;self._field_projection_key=None
        self.resume_plan_button.setEnabled(False);self.resume_plan_button.hide()
        self.set_save_buttons(False);self.set_saved_actions(False)
        self.detail_box.hide();self.custom_toggle.setChecked(False)
        dimensions=f"{len(draft.data):,} 行 · {len(self._draft_active.columns)} 个变量"
        self.set_dataset_sample(info.get("sample_type","unknown"))
        self.import_title.setText(info["source"] or info["name"])
        self.import_note.setText(dimensions)
        self.import_button.setText("重新导入数据")
        self.import_button.setVisible(self.dataset_id is None)
        self.preparation_options.show()
        self.set_stage(0)

    def begin_existing(self,entry):
        self.dataset_id=self.store.key(entry)
        self.suggested_name=entry["name"]
        self.begin_draft(entry["id"])
        self.install_proposal("saved","已保存数据",[])

    def return_to_editor(self):
        if self.busy:return
        if self.saved_preview_id:
            self.begin_existing(self.store.current(self.dataset_id))
            return
        plan=self.current_plan()
        if plan is not None:
            if self._table_plan!=plan.source:self.render_proposal()
            self.set_stage(1)

    def generate_proposal(self, *, config=None):
        if self.busy:return
        if self.draft.data.empty:return self.notify("请先导入数据。")
        local_actions=suggest_cleaning(self._draft_active,self.draft.codebook)
        if self.dataset_id:
            verified={action.column for action in local_actions if action.action=="variable_type"}
            local_actions=[action for action in local_actions if action.action!="rename" or
                           action.column in verified]
        if config is None:
            self.install_proposal("local","本机规则",local_actions);return
        if not self.model_consent(config):return
        from .desktop import model_cleaning
        data=self._draft_active.copy(deep=True);book={c:copy.deepcopy(self.draft.codebook[c]) for c in data};epoch=self._draft_epoch
        pending=self.plans["local"].actions() if "local" in self.plans else local_actions
        def done(actions):
            if epoch!=self._draft_epoch:return self.notify("预处理源已改变，旧方案未载入，请重新生成。")
            self.install_proposal(f"model:{config.profile_id}", f"{config.label or config.model} · {config.provider}", actions)
        self.execute(lambda:model_cleaning(data,config,book,pending),done,f"{config.model} · 数据处理方案")

    def install_proposal(self,source,label,actions):
        self._chosen_refs=[]
        self.plans[source]=PlanDraft.from_suggestions(self.draft.data,self.draft.codebook,actions,source,label)
        self.plans[source].recycled.update(self.draft.recycled.columns)
        if source!="saved":
            self.record_activity("生成数据处理方案",{"来源":label,"建议条数":len(actions)})
        self.plans[source].initial_signature=self.plans[source].signature()
        self.resume_plan_button.setEnabled(True);self.resume_plan_button.show()
        self.plan_choice.blockSignals(True);self.plan_choice.clear()
        for key,plan in self.plans.items():self.plan_choice.addItem(plan.label,key)
        self.plan_choice.setCurrentIndex(self.plan_choice.findData(source))
        self.plan_choice.blockSignals(False)
        self.select_plan(source);self.set_stage(1)

    def select_plan(self,source):
        if self.plan_choice.currentData()!=source:self._chosen_refs=[]
        index=self.plan_choice.findData(source)
        self.plan_choice.blockSignals(True);self.plan_choice.setCurrentIndex(index);self.plan_choice.blockSignals(False)
        self.render_proposal()

    def current_plan(self):
        return self.plans.get(self.plan_choice.currentData())

    def choose_proposal(self,*_):
        self._chosen_refs=[]
        if self.current_plan():self.render_proposal()

    def invalidate_preview(self):
        self._preview=None;self.saved_preview_id=None
        self.set_save_buttons(False);self.set_saved_actions(False)

    def set_save_buttons(self,enabled):
        self.save_dataset_button.setEnabled(enabled)
        self.save_as_button.setEnabled(enabled)

    def set_saved_actions(self,enabled):
        self.return_warehouse_button.setEnabled(enabled)
        self.use_saved_button.setEnabled(enabled)
        self.return_warehouse_button.setVisible(enabled)
        self.use_saved_button.setVisible(enabled)

    def render_proposal(self):
        plan=self.current_plan()
        if plan is None:return
        self.invalidate_preview();self.detail_box.hide();self._table_plan=None
        self.refresh_custom_fields()
        self.render_custom_queue()
        self.edit_status.clear()

    def variable_row(self,ref):
        try:index=self._visible_refs.index(ref)
        except ValueError:return -1
        return index+int(self._expanded_row is not None and index>=self._expanded_row)

    def variable_ref(self,row):
        item=self.proposal_table.item(row,1) if row>=0 else None
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def refresh_variable_rows(self,fields,book):
        from .desktop import button

        plan=self.current_plan()
        refs=tuple(ref for _,ref in fields)
        self._filling_plan=True
        if self._visible_refs==refs and self._table_plan==plan.source:
            for name,ref in fields:
                current=plan.rows.get(ref)
                self.proposal_table.item(self.variable_row(ref),2).setData(Qt.ItemDataRole.EditRole,
                                                                          current["name"] if current else name)
            self._filling_plan=False
            return
        previous=self._selected_ref
        self.close_answers()
        # Replaced widgets are deleted by Qt after the current event; hide them now
        # so successive inline operations cannot leave buttons over other cells.
        for row in range(self.proposal_table.rowCount()):
            for column in (3,4):
                old=self.proposal_table.cellWidget(row,column)
                if old:old.hide()
        self.proposal_table.clearContents()
        self.proposal_table.setRowCount(len(fields))
        self._visible_refs=refs;self._table_plan=plan.source
        for row,(name,ref) in enumerate(fields):
            value=plan.rows.get(ref)
            info=book.get(name,{})
            check=QTableWidgetItem();check.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked if ref in plan.checked else Qt.CheckState.Unchecked);self.proposal_table.setItem(row,0,check)
            original=readonly(ref if value else "新变量 · "+info.get("generation",{}).get("source",info.get("original",ref)))
            original.setIcon(self.proposal_table.style().standardIcon(QStyle.StandardPixmap.SP_ArrowRight))
            original.setData(Qt.ItemDataRole.UserRole,ref)
            self.proposal_table.setItem(row,1,original)
            self.proposal_table.setVerticalHeaderItem(row,QTableWidgetItem(str(row+1)))
            self.proposal_table.setItem(row,2,VariableNameItem(value["name"]) if value else readonly(name))
            key=plan.row_type(value) if value else info["variable_type"]
            if value:
                box=type_choice("type",TYPE_LABELS,key)
                box.setToolTip(VARIABLE_TYPES[key][3])
                box.currentIndexChanged.connect(lambda _,column=ref,b=box:self.plan_type_changed(column,b))
                self.proposal_table.setCellWidget(row,3,box)
            else:
                category=readonly(TYPE_LABELS[key]);category.setIcon(type_icon("type",key))
                category.setToolTip(VARIABLE_TYPES[key][3]);self.proposal_table.setItem(row,3,category)
            detail=button("判断详情",lambda _,column=ref:self.show_judgment(column));detail.setObjectName("rowDetails")
            self.proposal_table.setCellWidget(row,4,detail)
        self._filling_plan=False
        self._selected_ref=previous if previous in refs else None
        if self._selected_ref is not None:
            self.proposal_table.setCurrentCell(self.variable_row(self._selected_ref),1)

    def editor_variable_changed(self,row,_column,_previous_row,_previous_column):
        if self._filling_plan or self._linking_views:return
        if ref:=self.variable_ref(row):
            self._selected_ref=ref

    def editor_variable_clicked(self,row,column):
        if column==1 and (ref:=self.variable_ref(row)):
            self.show_answers(ref,toggle=True)

    def reorder_variable(self, source, target, after):
        plan = self.current_plan()
        if self.busy or plan is None or source == target or not {source, target}.issubset(self._visible_refs):
            return
        order = list(self._visible_refs)
        order.remove(source)
        order.insert(order.index(target) + int(after), source)
        if tuple(order) == self._visible_refs:
            return
        plan.column_order = order
        self.close_answers()
        self._selected_ref = source
        self.invalidate_preview()
        self.refresh_custom_fields()
        self.render_custom_queue()
        self.refresh_editor_data()

    def close_answers(self):
        if self._expanded_row is None:return
        original=self.proposal_table.item(self._expanded_row-1,1)
        if original:original.setIcon(self.proposal_table.style().standardIcon(QStyle.StandardPixmap.SP_ArrowRight))
        self.proposal_table.clearSpans()
        self.proposal_table.removeRow(self._expanded_row)
        self._expanded_row=self._expanded_ref=None

    def show_answers(self,ref,*,toggle=False):
        self._linking_views=True;self._filling_plan=True
        try:
            same=self._expanded_ref==ref
            self.close_answers()
            row=self.variable_row(ref)
            if row<0:return
            self._selected_ref=ref
            self.proposal_table.setCurrentCell(row,1)
            if same and toggle:return
            name=self._custom_names.get(ref)
            if self._editor_frame is None or name not in self._editor_book:return
            series,info=self._editor_frame[name],self._editor_book[name]
            panel,height=answer_panel(series,info)
            self._expanded_row=row+1;self._expanded_ref=ref
            self.proposal_table.insertRow(row+1)
            self.proposal_table.setVerticalHeaderItem(row+1,QTableWidgetItem(""))
            self.proposal_table.setSpan(row+1,0,1,self.proposal_table.columnCount())
            self.proposal_table.setCellWidget(row+1,0,panel)
            self.proposal_table.setRowHeight(row+1,height)
            self.proposal_table.item(row,1).setIcon(self.proposal_table.style().standardIcon(QStyle.StandardPixmap.SP_ArrowDown))
            self.proposal_table.scrollTo(self.proposal_table.model().index(row+1,0))
        finally:
            self._linking_views=False;self._filling_plan=False

    def editor_tab_changed(self,index):
        self.editor_filters.setVisible(index!=2)
        if index==1:self.refresh_editor_data()
        elif index==2:self.restore_step_selection()
        elif index==0 and self._selected_ref is not None:
            row=self.variable_row(self._selected_ref)
            if row>=0 and not self.proposal_table.isRowHidden(row):
                self.show_answers(self._selected_ref)

    def apply_editor_filters(self):
        self._linking_views=True
        try:
            for ref in self._visible_refs:
                self.proposal_table.setRowHidden(self.variable_row(ref),not self.editor_matches(ref))
            if self._expanded_row is not None:
                self.proposal_table.setRowHidden(self._expanded_row,not self.editor_matches(self._expanded_ref))
            row=self.variable_row(self._selected_ref)
            if row>=0 and not self.proposal_table.isRowHidden(row):
                self.proposal_table.setCurrentCell(row,1)
            else:
                self.proposal_table.clearSelection()
                self.proposal_table.setCurrentIndex(QModelIndex())
        finally:
            self._linking_views=False
        if self.editor_tabs.currentIndex()==1:self.refresh_editor_data()
        self.filter_recycled()

    def editor_matches(self,ref):
        name=self._custom_names.get(ref,ref)
        info=self._editor_book.get(name,{})
        value=self.current_plan().rows.get(ref) if self.current_plan() else None
        shown_name = PENDING_NAME if value and pending_name(value["name"]) else value["name"] if value else name
        return self.editor_filters.matches(shown_name,info.get("original",ref),
                                           self.current_plan().row_type(value) if value else info.get("variable_type"))

    def refresh_editor_data(self,*_):
        from .desktop import fill_table

        if self._editor_frame is None:return
        self._linking_views=True
        try:
            frame=self._editor_frame
            self.editor_codes.setVisible(any(info.get("survey_encoding") for info in self._editor_book.values()))
            visible=frame if self.editor_codes.isChecked() else labeled_frame(frame,self._editor_book)
            fill_table(self.editor_data,visible)
            self.editor_data.selectionModel().currentChanged.connect(self.editor_data_selected)
            for i,column in enumerate(visible):
                self.editor_data.setColumnHidden(i,not self.editor_matches(self._editor_refs[column]))
            name=self._custom_names.get(self._selected_ref)
            if len(visible) and name in visible and self.editor_matches(self._selected_ref):
                column=visible.columns.get_loc(name);index=self.editor_data.model().index(0,column)
                self.editor_data.setCurrentIndex(index);self.editor_data.selectColumn(column)
                self.editor_data.scrollTo(index,QAbstractItemView.ScrollHint.PositionAtCenter)
        finally:
            self._linking_views=False

    def editor_data_selected(self,index,_previous):
        if not self._linking_views and index.isValid():
            name=self.editor_data.model().frame.columns[index.column()]
            self._selected_ref=self._editor_refs[name]

    def edit_data_cell(self, index):
        if self.busy or not index.isValid() or self._projection_error:
            return
        visible = self.editor_data.model().frame
        name = visible.columns[index.column()]
        shown = visible.iat[index.row(),index.column()]
        previous = "" if pd.isna(shown) else str(shown)
        text, accepted = QInputDialog.getMultiLineText(
            self, "编辑单元格", f"第 {index.row()+1} 行 · {name}\n留空表示缺失，确认后可在「处理步骤」中撤销。", previous
        )
        if not accepted or text == previous:
            return
        plan = self.current_plan()
        candidate = copy.deepcopy(plan)
        config = {"row": int(visible.index[index.row()]) + 1, "input": text,
                  "codes": self.editor_codes.isChecked()}
        candidate.user_actions.append(CleaningAction(
            "edit_cell", self._editor_refs[name], json.dumps(config, ensure_ascii=False), "手动修改单元格"
        ))
        try:
            candidate.fields(self.draft)
        except (ValueError, TypeError, OverflowError) as exc:
            return self.notify(str(exc))
        row, column = index.row(), index.column()
        self.plans[plan.source] = candidate
        self.render_proposal()
        self.editor_data.setCurrentIndex(self.editor_data.model().index(row,column))

    def plan_item_changed(self,item):
        if self._filling_plan or not self.current_plan():return
        c=self.variable_ref(item.row())
        if c is None:return
        plan=self.current_plan()
        if item.column()==0:
            if item.checkState()==Qt.CheckState.Checked:plan.checked.add(c)
            else:plan.checked.discard(c)
            self.update_batch_controls()
            return
        elif item.column()==2 and c in plan.rows:
            text=item.data(Qt.ItemDataRole.EditRole) or ""
            plan.rows[c]["name"]="" if pending_name(text) else text.strip()
        else:return
        self.invalidate_preview()
        self.refresh_custom_fields()

    def update_batch_controls(self):
        plan=self.current_plan()
        selected=set(self._visible_refs)&plan.checked if plan else set()
        self.batch_select.setText("全不选" if self._visible_refs and len(selected)==len(self._visible_refs) else "全选")
        self.batch_select.setEnabled(bool(self._visible_refs))
        self.batch_delete.setEnabled(bool(selected))
        self.batch_encode.setEnabled(bool(selected))
        self.batch_button.setText(f"批量处理 ({len(selected)})" if selected else "批量处理")

    def toggle_batch_selection(self):
        plan=self.current_plan()
        if plan is None:return
        visible=set(self._visible_refs)
        enabled=not visible.issubset(plan.checked)
        if enabled:plan.checked.update(visible)
        else:plan.checked.difference_update(visible)
        self._filling_plan=True
        try:
            for ref in self._visible_refs:
                self.proposal_table.item(self.variable_row(ref),0).setCheckState(
                    Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
        finally:
            self._filling_plan=False
        self.update_batch_controls()

    def recycle_selected_variables(self):
        plan=self.current_plan()
        if plan is None or self.busy:return
        selected=set(self._visible_refs)&plan.checked
        if not selected:return
        plan.recycled.update(selected)
        plan.checked.difference_update(selected)
        self.invalidate_preview();self.refresh_custom_fields();self.render_custom_queue()
        self.edit_status.setText(f"{len(selected)} 个变量已移入回收站。")

    def restore_variables(self,refs):
        plan=self.current_plan()
        if plan is None:return
        restored=plan.recycled.intersection(refs)
        if not restored:return
        plan.recycled.difference_update(restored)
        self.invalidate_preview();self.refresh_custom_fields();self.render_custom_queue()
        self.edit_status.setText(f"已恢复 {len(restored)} 个变量。")

    def refresh_recycled(self,frame,book):
        tree=self.recycle_tree
        expanded={ref for ref,item in self._recycle_items.items() if item.isExpanded()}
        selected=self.selected_recycled_refs()
        tree.clear()
        self._recycle_items={}
        self._recycle_inputs={}
        for name,ref in self._recycled_fields:
            info=book[name];kind=info["variable_type"]
            item=QTreeWidgetItem([name,TYPE_LABELS[kind]])
            item.setData(0,Qt.ItemDataRole.UserRole,ref)
            item.setToolTip(0,info.get("original",name))
            item.setIcon(1,type_icon("type",kind));item.setToolTip(1,VARIABLE_TYPES[kind][3])
            item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
            self._recycle_inputs[ref]=(frame[name],info)
            self._recycle_items[ref]=item
            tree.addTopLevelItem(item)
            if ref in selected:item.setSelected(True)
            if ref in expanded:item.setExpanded(True)
        count=len(self._recycle_items)
        self.editor_tabs.bar.setTabText(3,f"回收站 ({count})" if count else "回收站")

    def filter_recycled(self):
        matches=0
        for ref,item in self._recycle_items.items():
            _,info=self._recycle_inputs[ref]
            visible=self.editor_filters.matches(item.text(0),info.get("original",ref),info["variable_type"])
            item.setHidden(not visible)
            matches+=visible
        count=len(self._recycle_items)
        self.recycle_summary.setText("回收站为空。" if not count else f"显示 {matches} / {count} 个变量")
        self.update_recycle_selection()

    def toggle_recycled_answers(self,item,_column):
        if item.parent() is None:item.setExpanded(not item.isExpanded())

    def expand_recycled(self,item):
        if item.childCount():return
        ref=item.data(0,Qt.ItemDataRole.UserRole)
        panel,height=answer_panel(*self._recycle_inputs[ref])
        preview=QTreeWidgetItem(item)
        preview.setFirstColumnSpanned(True);preview.setFlags(Qt.ItemFlag.ItemIsEnabled)
        panel.setFixedHeight(height)
        self.recycle_tree.setItemWidget(preview,0,panel)

    def selected_recycled_refs(self):
        return {item.data(0,Qt.ItemDataRole.UserRole) for item in self.recycle_tree.selectedItems() if not item.isHidden()}

    def update_recycle_selection(self):
        selected=bool(self.selected_recycled_refs())
        for control in (self.delete_recycled_button,self.restore_recycled_button,self.cancel_recycled_button):
            control.setEnabled(selected)

    def restore_selected_variables(self):
        if not self.busy:self.restore_variables(self.selected_recycled_refs())

    def delete_recycled_variables(self):
        if self.busy:return
        plan=self.current_plan()
        selected=self.selected_recycled_refs() & plan.recycled
        if not selected or not self.host.confirm_close(
                f"永久删除回收站中的 {len(selected)} 个变量？保存后当前版本将无法恢复这些变量。原始数据和历史版本可继续查看。"):
            return
        plan.recycled.difference_update(selected)
        plan.purged.update(selected)
        self.invalidate_preview()
        self.refresh_custom_fields()
        self.render_custom_queue()
        self.edit_status.setText(f"已移除 {len(selected)} 个变量。预览并保存后生效。")

    def plan_type_changed(self,c,box):
        if self._filling_plan:return
        plan=self.current_plan()
        plan.set_variable_type(c,box.currentData())
        current=plan.row_type(plan.rows[c])
        if current!=box.currentData():
            box.blockSignals(True);box.setCurrentIndex(box.findData(current));box.blockSignals(False)
        box.setToolTip(VARIABLE_TYPES[current][3])
        self.detail_box.hide()
        self.invalidate_preview()
        self.refresh_custom_fields()

    def show_judgment(self,c):
        plan=self.current_plan();value=plan.rows.get(c)
        name=self._custom_names.get(c,c)
        info=self._editor_book.get(name,self.draft.codebook.get(c,{}))
        self.detail_title.setText((value["name"] or PENDING_NAME) if value else name)
        type_name,_,_,description=VARIABLE_TYPES[plan.row_type(value) if value else info["variable_type"]]
        lines=[f"原题干：{info.get('original',c)}",f"变量类型：{type_name}。{description}"]
        if value:
            series=self.draft.data[c]
            current=STORAGE_LABELS[storage_type(series,info.get("unit"))]
            lines += [f"原始表示：{current}（{series.dtype}）",f"自动判断：{value['evidence']}"]
            lines += [f"{ACTION_LABELS.get(a['action'],a['action'])}{'：'+a['value'] if a['value'] else ''}\n依据：{a['reason']}" for a in value["recommendations"]]
        if generation:=info.get("generation"):
            lines += [f"来源变量：{generation['source']}",generation["detail"],f"编码依据：{generation['reason']}"]
        elif info.get("encoding_reason"):
            lines.append(f"编码依据：{info['encoding_reason']}")
        if info.get("value_labels"):
            lines.append("值标签："+ "、".join(f"{code} = {label}" for code,label in info["value_labels"].items()))
        record=info.get("processing_code")
        if record:
            lines.append("生成方式："+ACTION_LABELS.get(record["operation"],record["operation"]))
            lines.append("输入变量："+"、".join(record["sources"]))
            if record.get("reason"):lines.append("生成依据："+record["reason"])
        self.detail_text.setPlainText("\n\n".join(lines))
        while self.detail_check_layout.count():
            child=self.detail_check_layout.takeAt(0)
            if child.widget():child.widget().deleteLater()
        if record:
            from .desktop import button,show_processing_code
            controls=QWidget();row=QHBoxLayout(controls);row.setContentsMargins(0,0,0,0)
            row.addWidget(button("显示 Python 代码",lambda:show_processing_code(self,record,"python")))
            row.addWidget(button("显示 R 代码",lambda:show_processing_code(self,record,"r")))
            row.addStretch()
            self.detail_check_layout.addWidget(controls)
        for index,a in enumerate(plan.optional if value else ()):
            if a.column not in {c,""}:continue
            text=f"{ACTION_LABELS.get(a.action,a.action)} · {a.value}"+("（改变行/列，需手动选择）" if a.action in STRUCTURAL_ACTIONS else "")
            row_widget=QWidget();row_layout=QHBoxLayout(row_widget);row_layout.setContentsMargins(0,0,0,0)
            check=QCheckBox(text);check.setToolTip(a.reason);check.setChecked(a.selected)
            check.toggled.connect(lambda enabled,i=index:self.toggle_optional(i,enabled));row_layout.addWidget(check)
            parameter=QLineEdit(a.value);parameter.setPlaceholderText("操作参数（可改）");parameter.setToolTip(a.reason)
            parameter.textChanged.connect(lambda value,i=index:self.optional_parameter_changed(i,value));row_layout.addWidget(parameter,1)
            self.detail_check_layout.addWidget(row_widget)
        self.detail_box.show()

    def toggle_optional(self,index,enabled):
        plan=self.current_plan();plan.optional[index].selected=enabled
        if enabled:plan.approved.add(index)
        else:plan.approved.discard(index)
        self.invalidate_preview()
        self.refresh_custom_fields()

    def optional_parameter_changed(self,index,value):
        self.current_plan().optional[index].value=value;self.invalidate_preview();self.refresh_custom_fields()

    def variable_picker(self):
        grid=QTableWidget(0,2)
        grid.setObjectName("variablePicker")
        grid.setHorizontalHeaderLabels(["序号","变量"])
        grid.verticalHeader().hide()
        grid.verticalHeader().setDefaultSectionSize(27)
        grid.setColumnWidth(0,58)
        grid.horizontalHeader().setStretchLastSection(True)
        grid.setAlternatingRowColors(True)
        grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        grid.setMinimumHeight(176)
        grid.setMaximumHeight(210)
        return grid

    def refresh_custom_fields(self):
        plan=self.current_plan()
        if plan is None:return
        key=(self._draft_epoch,plan.signature())
        try:
            if getattr(self,"_field_projection_key",None)!=key:
                self._field_projection=plan.fields(self.draft);self._field_projection_key=key
            frame,book,references=self._field_projection
            fields=list(references.items())
            self._projection_error=""
        except Exception as exc:
            frame=None;book={};fields=[(c,c) for c in plan.rows]
            self._projection_error=f"方案需调整后才能使用新变量：{exc}"
        self._recycled_fields=[(name,ref) for name,ref in fields if ref in plan.recycled]
        fields=[(name,ref) for name,ref in fields if ref not in plan.recycled and ref not in plan.purged]
        self._custom_names={reference:name for name,reference in fields};self._custom_book=book
        self._editor_frame=(frame if frame is not None else self.draft.data).loc[:,[name for name,_ in fields]]
        self._editor_book=book if frame is not None else self.draft.codebook
        self._editor_refs=dict(fields)
        self._picker_rows={};self._picker_inputs={};self._picker_matches.clear()
        for number,(name,reference) in enumerate(fields,1):
            info=book.get(name,self.draft.codebook.get(reference,{}))
            self._picker_inputs[reference]=(frame[name] if frame is not None else self.draft.data[reference], info)
            new=reference not in plan.rows
            type_name=TYPE_LABELS[info.get("variable_type","review")]
            tooltip=f"{'新变量' if new else '输入变量'}：{name}\n变量类型：{type_name}\n来源：{info.get('original',reference)}"
            self._picker_rows[reference]=(number,name,tooltip,new)
        self.render_variable_picker(reconcile=True)
        self.refresh_variable_rows(fields,self._editor_book)
        self.refresh_recycled(frame if frame is not None else self.draft.data,self._editor_book)
        self.update_batch_controls()
        if self.editor_tabs.currentIndex()==0 and self._expanded_ref in self._visible_refs:self.show_answers(self._expanded_ref)
        self.apply_editor_filters()

    def matching_fields(self, position=0):
        kind, parameter = self._custom_kind, self.custom_value.text().strip()
        denominator=kind=="derive_ratio" and position>0
        key=(kind,parameter,denominator)
        if key not in self._picker_matches:
            if len(self._picker_matches)>=16:self._picker_matches.clear()
            self._picker_matches[key]={reference for reference,(series,info) in self._picker_inputs.items()
                                       if column_matches_operation(kind,series,info,parameter,denominator=denominator)}
        return self._picker_matches[key]

    def picker_limit(self):
        return 2 if self._custom_kind in {"derive_difference","derive_ratio"} else len(self._picker_rows)

    def render_variable_picker(self, *, reconcile=False):
        removed=0
        if reconcile:
            retained=[]
            for reference in self._chosen_refs:
                if len(retained)<self.picker_limit() and reference in self.matching_fields(len(retained)):
                    retained.append(reference)
                else:
                    removed+=1
            self._chosen_refs=retained
        matches=self.matching_fields(len(self._chosen_refs))
        incompatible={ref for index,ref in enumerate(self._chosen_refs) if ref not in self.matching_fields(index)}
        available=[ref for ref in self._picker_rows if ref in matches and ref not in self._chosen_refs]

        for grid,references in [(self.custom_fields,available),
                                (self.chosen_fields,self._chosen_refs)]:
            grid.clearContents();grid.setRowCount(len(references))
            for row,reference in enumerate(references):
                number,name,tooltip,new=self._picker_rows[reference]
                index=readonly(f"{number:03d}");index.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item=readonly(name);item.setData(Qt.ItemDataRole.UserRole,reference);item.setToolTip(tooltip)
                if reference in incompatible:
                    item.setToolTip(tooltip+"\n不符合当前处理参数，请移回或调整参数。")
                if new:
                    font=item.font();font.setBold(True);item.setFont(font)
                grid.setItem(row,0,index);grid.setItem(row,1,item)
        selected=len(self._chosen_refs)
        minimum={"derive_difference":2,"derive_ratio":2,"flag_straight":3}.get(self._custom_kind,1)
        whole_table=self._custom_kind in TABLE_OPERATIONS
        self.custom_add.setEnabled(bool(available) and selected<self.picker_limit())
        self.custom_remove.setEnabled(bool(selected))
        may_submit=whole_table or (selected>=minimum and not incompatible)
        self.custom_submit.setEnabled(may_submit)
        if whole_table:
            status="此操作针对整表，无需选择变量。"
        else:
            hidden=len(self._picker_rows)-len(matches.union(self._chosen_refs))
            status=f"可选 {len(available)} 项 · 已选 {selected} 项 · 已筛除 {hidden} 项。"
            if not available and selected==0:status+=" 当前没有符合条件的变量。"
            if self._custom_kind=="derive_ratio" and selected==1:status+=" 右栏第 2 项为分母，含零值的列已筛除。"
            if incompatible:status+=" 已选项有列不符合参数，请调整参数或移回。"
        if removed:status+=f" 已移回 {removed} 个不符合当前方式或列数要求的已选项。"
        self.custom_field_status.setText(self._projection_error or status)

    def add_custom_fields(self,rows=None):
        if rows is None:rows=sorted(index.row() for index in self.custom_fields.selectionModel().selectedRows())
        references=[self.custom_fields.item(row,1).data(Qt.ItemDataRole.UserRole) for row in rows]
        for reference in references:
            if len(self._chosen_refs)>=self.picker_limit():break
            if reference in self.matching_fields(len(self._chosen_refs)):
                self._chosen_refs.append(reference)
        self.render_variable_picker()

    def remove_custom_fields(self,rows=None):
        if rows is None:rows=[index.row() for index in self.chosen_fields.selectionModel().selectedRows()]
        for row in sorted(set(rows),reverse=True):del self._chosen_refs[row]
        self.render_variable_picker()

    def refresh_custom_operations(self,*_):
        self.custom_operation.blockSignals(True)
        self.custom_operation.clear()
        for label,key,help_text in OPERATIONS[self.custom_category.currentText()]:self.custom_operation.addItem(label,(key,help_text))
        self.custom_operation.blockSignals(False)
        self.refresh_custom_help()

    def refresh_custom_help(self,*_):
        data=self.custom_operation.currentData()
        if not data:return
        kind,help_text=data
        if kind!=self._custom_kind:
            self._custom_kind=kind
            self.custom_value.clear()
        self.custom_output_row.setVisible(kind not in ROW_OPERATIONS|INSPECTIONS|IMPLICIT_OUTPUTS|{"short_name","rename_replace"})
        self.custom_parameter_row.setVisible(kind not in NO_PARAMETERS)
        self.custom_output.setPlaceholderText("填写名称。多列可用 {name} 引用来源变量名")
        self.custom_value.setPlaceholderText(help_text)
        self.custom_submit.setText("查看概览" if kind in INSPECTIONS else "加入样本处理" if kind in ROW_OPERATIONS else "生成变量")
        self.custom_submit.setMenu(None if kind in INSPECTIONS else self.custom_menu)
        self.custom_help.setText(help_text if kind in ROW_OPERATIONS|INSPECTIONS else f"{help_text} · 生成项会新增列，来源列保留。")
        self.render_variable_picker(reconcile=True)

    def queue_custom(self, *, config=None):
        if self.busy:return self.notify("当前任务仍在进行，请稍候。")
        plan=self.current_plan()
        if plan is None:return
        try:
            kind=self.custom_operation.currentData()[0]
            columns=list(self._chosen_refs);parameter=self.custom_value.text();output=self.custom_output.text().strip()
            if kind in INSPECTIONS:
                frame,book,_=plan.fields(self.draft)
                self.detail_title.setText("当前方案数据质量概览" if kind=="quality" else "当前方案多选题概览")
                value=pd.DataFrame(profile_data(frame)["fields"]) if kind=="quality" else multiselect_summary(frame,book)
                while self.detail_check_layout.count():
                    child=self.detail_check_layout.takeAt(0)
                    if child.widget():child.widget().deleteLater()
                self.detail_text.setPlainText(value.to_string(index=False));self.detail_box.show();return
            invalid=[self._custom_names[ref] for index,ref in enumerate(columns) if ref not in self.matching_fields(index)]
            if invalid:raise ValueError("下列变量不符合当前处理条件："+"、".join(invalid))
            actions=self.build_custom_actions(kind,columns,parameter,output)
            if config is None:
                self.apply_custom_actions(plan,actions,kind,output)
                return
            if not self.model_consent(config,generation=True):return
            can_name=not output and not self.custom_output_row.isHidden() and len(actions)==1
            fields=[]
            for ref in columns:
                info=self._picker_inputs[ref][1]
                fields.append({"name":self._custom_names[ref],"type":TYPE_LABELS[info["variable_type"]],"unit":info.get("unit","")})
            payload={"operation":ACTION_LABELS.get(kind,kind),"parameter":parameter,"requested_name":output,
                     "allow_name":can_name,"fields":fields}
            signature=plan.signature();epoch=self._draft_epoch
            def done(advice):
                if epoch!=self._draft_epoch or self.current_plan() is not plan or plan.signature()!=signature:
                    return self.notify("方案已改变，请重新发起处理。")
                if not advice.approved:return self.notify(f"{config.model} 的审核意见\n{advice.reason}")
                name=advice.name.strip()
                reviewed=self.build_custom_actions(kind,columns,parameter,name) if can_name and name else actions
                for action in reviewed:action.reason=f"{config.provider} · {config.model}：{advice.reason}"
                self.apply_custom_actions(plan,reviewed,kind,output)
            self.execute(lambda:review_variable_creation(config,payload),done,f"{config.model} · {ACTION_LABELS.get(kind,kind)}")
        except Exception as exc:self.notify(str(exc))

    def apply_custom_actions(self,plan,actions,kind,output):
        candidate=copy.deepcopy(plan)
        candidate.user_actions.extend(actions)
        projected=candidate.fields(self.draft)
        self.plans[plan.source]=candidate
        self._field_projection=projected
        self._field_projection_key=(self._draft_epoch,candidate.signature())
        self.invalidate_preview();self.refresh_custom_fields();self.render_custom_queue()
        if self.custom_output.text().strip()==output:self.custom_output.clear()
        self.edit_status.setText("已加入样本处理步骤。" if kind in ROW_OPERATIONS else "新变量已生成，可在变量表和处理步骤中查看。")

    def queue_survey_batch(self, *, config=None):
        if self.busy:return self.notify("当前任务仍在进行，请稍候。")
        plan=self.current_plan()
        if plan is None:return
        try:
            frame,book,references=plan.fields(self.draft)
            included={name:ref for name,ref in references.items() if ref in plan.checked and ref not in plan.recycled}
            if not included:return self.notify("请先勾选要编码的变量。")
            fields,review=batch_fields(frame,book,included)
            if config is None or not fields:
                self.apply_survey_batch(plan,batch_actions(fields),review)
                return
            if not self.model_consent(config,encoding=True):return
            signature=plan.signature();epoch=self._draft_epoch
            def done(actions):
                if epoch!=self._draft_epoch or self.current_plan() is not plan or plan.signature()!=signature:
                    return self.notify("方案已改变，请重新发起批量编码。")
                self.apply_survey_batch(plan,actions,review)
            self.execute(lambda:model_batch_actions(config,fields),done,f"{config.model} · 批量编码")
        except Exception as exc:self.notify(str(exc))

    def apply_survey_batch(self,plan,actions,review):
        status="没有可批量编码的新题项。"
        if actions:
            candidate=copy.deepcopy(plan)
            candidate.user_actions.extend(actions)
            projected=candidate.fields(self.draft)
            self.plans[plan.source]=candidate
            self._field_projection=projected
            self._field_projection_key=(self._draft_epoch,candidate.signature())
            self.invalidate_preview();self.refresh_custom_fields();self.render_custom_queue()
            multi=sum(a.action=="multiselect" for a in actions)
            status=f"已编码 {len(actions)-multi} 个单选字段，拆分 {multi} 道多选题。"
        if review:status+=" 建议手动核对："+"、".join(review)+"。"
        self.edit_status.setText(status)

    def build_custom_actions(self,kind,columns,parameter,output):
        reason="使用者明确加入方案"
        if kind=="deduplicate":return [CleaningAction(kind,value=json.dumps(list(self._editor_refs.values()),ensure_ascii=False),reason=reason)]
        if not columns:raise ValueError("请从左栏添加变量到“已选变量”。")
        if kind in WHOLE_ACTIONS:
            config={"columns":columns,"name":output}
            if kind=="flag_straight":config["name"]=output or "直线作答标记"
            if kind=="flag_row_missing":config.update(name="高缺失标记",threshold=float(parameter or .5))
            return [CleaningAction(kind,"",json.dumps(config,ensure_ascii=False),reason,trace={})]
        actions=[]
        for column in columns:
            name=self._custom_names[column]
            value="" if kind in NO_PARAMETERS else parameter
            if kind in COLUMN_ACTIONS|ROW_OPERATIONS:
                if kind=="copy":value=output.replace("{name}",name) or f"{name}_副本"
                if kind=="multiselect" and not value:value=self._custom_book.get(name,{}).get("separator",MULTI_SEPARATOR)
                actions.append(CleaningAction(kind,column,value,reason,trace={} if kind in COLUMN_ACTIONS else None))
                continue
            if kind in {"short_name","rename","rename_replace"}:
                new_name=output.replace("{name}",name)
                if kind=="short_name":new_name=short_name(column)
                elif kind=="rename_replace":
                    mapping=json.loads(parameter);new_name=name.replace(mapping["旧"],mapping["新"])
                if not new_name or new_name==name:new_name=f"{name}_副本"
                actions.append(CleaningAction("copy",column,new_name,reason,trace={}))
                continue
            new_name=output.replace("{name}",name) or f"{name}_{ACTION_LABELS[kind]}"
            config={"name":new_name,"operation":kind,"parameter":value}
            actions.append(CleaningAction("derive_transform",column,json.dumps(config,ensure_ascii=False),reason))
        return actions

    def render_custom_queue(self):
        self.custom_queue.blockSignals(True)
        self.custom_queue.clear();self._step_refs=[]
        names=self._custom_names
        for index,action in enumerate(self.current_plan().user_actions,1):
            inputs=[action.column] if action.column else []
            outputs=[]
            source=names.get(action.column,action.column)
            label=ACTION_LABELS.get(action.action,action.action)
            parameter=action.value
            if action.action=="survey_encode":
                parameter=""
                outputs=[action.column,json.loads(action.value).get("supplement")]
            elif action.action=="edit_cell":
                config=json.loads(parameter)
                parameter=f"输入表第 {config['row']} 行"
            elif action.action=="derive_transform":
                config=json.loads(parameter);label=ACTION_LABELS[config["operation"]];parameter=config["name"]
                outputs=[parameter]
            elif action.action in WHOLE_ACTIONS:
                config=json.loads(parameter)
                inputs=config["columns"]
                source="、".join(names.get(c,c) for c in inputs);parameter=config["name"]
                outputs=[parameter]
            elif action.action=="copy":
                outputs=[parameter]
            elif action.action in {"multiselect","onehot"}:
                outputs=[ref for ref in names if ref.startswith(action.column+"__")]
            elif action.action in {"flag_missing","flag_iqr","flag_duration"}:
                suffix={"flag_missing":"缺失标记","flag_iqr":"异常标记","flag_duration":"低用时"}[action.action]
                outputs=[f"{action.column}_{suffix}"]
            description=" · ".join(part for part in (label,source,parameter) if part)
            self.custom_queue.addItem(f"{index}. {description}")
            self._step_refs.append(([ref for ref in outputs if ref in names],[ref for ref in inputs if ref in names]))
        self.custom_queue.blockSignals(False)
        self.restore_step_selection()

    def restore_step_selection(self):
        ref=self._selected_ref
        row=next((i for i,(outputs,_) in enumerate(self._step_refs) if ref in outputs),-1)
        if row<0:
            row=next((i for i,(_,inputs) in enumerate(self._step_refs) if ref in inputs),-1)
        self.custom_queue.blockSignals(True)
        self.custom_queue.setCurrentRow(row)
        if row>=0:self.custom_queue.scrollToItem(self.custom_queue.item(row))
        self.custom_queue.blockSignals(False)
        self.remove_step_button.setEnabled(row>=0)

    def editor_step_selected(self,row):
        self.remove_step_button.setEnabled(row>=0)
        if not 0<=row<len(self._step_refs):return
        outputs,inputs=self._step_refs[row]
        choices=outputs or inputs
        if choices and self._selected_ref not in choices:self._selected_ref=choices[0]

    def remove_custom(self):
        index=self.custom_queue.currentRow()
        if index<0:return
        plan=self.current_plan();candidate=copy.deepcopy(plan);candidate.user_actions.pop(index)
        try:
            _,_,refs=candidate.fields(self.draft)
            candidate.recycled.intersection_update(refs.values())
            candidate.purged.intersection_update(refs.values())
            candidate.checked.intersection_update(refs.values())
        except Exception as exc:return self.notify(f"此操作仍被后续步骤依赖，或移除后方案无法执行。请先调整相关步骤。\n{exc}")
        self.plans[plan.source]=candidate;self.render_proposal()

    def preview_dataset(self):
        try:
            plan=self.current_plan()
            if plan is None:raise ValueError("请先选择生成方式并生成方案。")
            frame,book,log,references=plan.preview(self.draft,with_references=True)
            archived=[c for c in frame if references[c] in plan.recycled]
            columns=[c for c in frame if references[c] not in plan.recycled and references[c] not in plan.purged]
            if not columns:raise ValueError("请从回收站恢复至少一个变量，再预览保存。")
            self._preview={"full":frame,"book":book,"log":log,"columns":columns,"archived":archived,"references":references,
                           "signature":plan.signature(),"epoch":self._draft_epoch}
            from .desktop import fill_table
            self.preview_codes.blockSignals(True);self.preview_codes.setChecked(False);self.preview_codes.blockSignals(False)
            before=self._draft_active
            fill_table(self.preview_before,labeled_frame(before.head(1000),self.draft.codebook))
            self.preview_link.key=self._selected_ref
            self.preview_link.bind(self.preview_before,before.columns,columns=True)
            self.update_preview_views()
            self.dataset_name.setReadOnly(self.dataset_id is not None)
            self.dataset_name.setText(self.store.current(self.dataset_id)["name"] if self.dataset_id else self.suggested_name)
            self.save_dataset_button.setText("修改到原数据集" if self.dataset_id else "保存到数据集仓库")
            self.save_as_button.setVisible(self.dataset_id is not None)
            self.sample_type_button.setEnabled(True)
            self.saved_preview_id=None;self.set_saved_actions(False)
            self.set_save_buttons(True)
            self.save_status.setText("待保存")
            self.set_stage(2)
        except Exception as exc:self.notify(str(exc))

    def update_preview_views(self):
        from .desktop import fill_table
        p=self._preview
        if p is None:return
        columns=p["columns"];data=p["full"].loc[:,columns]
        book={c:p["book"][c] for c in columns}
        self.preview_codes.setVisible(any(info.get("survey_encoding") for info in book.values()))
        preview=data.head(1000)
        self.preview_limit.setVisible(max(len(data),len(self._draft_active))>1000)
        fill_table(self.preview_data,preview if self.preview_codes.isChecked() else labeled_frame(preview,book))
        fill_table(self.preview_book,dictionary_frame(data,book))
        keys=[p["references"][c] for c in columns]
        self.preview_link.bind(self.preview_data,keys,columns=True)
        self.preview_link.bind(self.preview_book,keys)
        self.restore_preview_selection(self.preview_tabs.currentIndex())
        self.preview_summary.setText(f"仅预览 · 行 {len(self._draft_active):,} → {len(data):,} · 变量 {len(self._draft_active.columns)} → {len(columns)} · 方案：{self.current_plan().label}")

    def restore_preview_selection(self,index):
        if self._preview is not None and 0<=index<len(self.preview_grids):
            self.preview_link.restore(self.preview_grids[index])

    def preview_name_changed(self,*_):
        self.saved_preview_id=None;self.set_saved_actions(False)
        if self.dataset_id is None:
            name=self.dataset_name.text().strip() or self.suggested_name
            self.host.rename_processing_panel(self,name)

    def save_dataset_as(self):
        if self.saved_preview_id or not self.dataset_id or not self._preview:return
        if not self.check_pending_names():return
        name=self.dataset_name.text()
        new_name,accepted=QInputDialog.getText(self,"另存为新数据集","新数据集名称",
                                               text=self.store.unique_name(name+" 副本"))
        if accepted:self.save_dataset(new_name)

    def check_pending_names(self):
        plan=self.current_plan()
        unresolved=[(i,ref) for i,ref in enumerate(self._visible_refs,1) if ref in plan.rows and
                    pending_name(plan.rows[ref]["name"])]
        if not unresolved:return True
        fields="、".join(f"第 {i} 项「{ref}」" for i,ref in unresolved[:10])
        if len(unresolved)>10:fields+=f"等 {len(unresolved)} 项"
        self.notify(f"请先在编辑数据 → 变量表中为{fields}填写分析变量名，再预览保存。")
        first=unresolved[0][1]
        with QSignalBlocker(self.editor_filters.search), QSignalBlocker(self.editor_filters.types):
            self.editor_filters.search.clear()
            self.editor_filters.types.setCurrentIndex(0)
        self.close_answers()
        self._selected_ref=first
        self.editor_tabs.setCurrentIndex(0)
        self.apply_editor_filters()
        self.set_stage(1)
        row=self.variable_row(first)
        self.proposal_table.setCurrentCell(row,2)
        self.proposal_table.scrollToItem(self.proposal_table.item(row,2))
        self.invalidate_preview()
        return False

    def save_dataset(self, new_name=None):
        if isinstance(new_name,bool):new_name=None
        try:
            if self.saved_preview_id:return
            p=self._preview;plan=self.current_plan()
            if p is None or p["epoch"]!=self._draft_epoch or p["signature"]!=plan.signature():raise ValueError("方案已改变，请重新预览后保存。")
            if not self.check_pending_names():return
            if self.dataset_sample=="unknown":
                self.sample_type_button.setFocus()
                return self.notify("请先选择样本类型，再保存数据集。")
            columns=p["columns"];full=p["full"]
            if not columns:raise ValueError("至少保留一个变量。")
            archived=p["archived"]
            log=copy.deepcopy(self.draft.log)+copy.deepcopy(p["log"])
            if archived or plan.purged or len(self.draft.recycled.columns):
                log.append(CleaningAction("retain","",json.dumps(columns,ensure_ascii=False),
                                          "按变量回收站状态保存当前数据列").to_dict())
            w=Workspace(raw=self.draft.raw.copy(deep=True),data=full.loc[:,columns].copy(),
                        source=self.draft.source,codebook={c:copy.deepcopy(p["book"][c]) for c in columns},log=log,confirmed=True,
                        recycled=full.loc[:,archived].copy(),recycled_codebook={c:copy.deepcopy(p["book"][c]) for c in archived},
                        column_order=[c for c in full if c in columns or c in archived])
            target=None if new_name is not None else self.dataset_id
            name=new_name if new_name is not None else self.store.current(target)["name"] if target else self.dataset_name.text()
            info=self.store.save(w,name,"derived",self.draft_info["source_id"],self.draft_info["id"],
                                 {"plan_source":plan.source,"plan_label":plan.label,
                                  "修改前样本类型":self.draft_info.get("sample_type","unknown"),
                                  "保存方式":"更新原数据集" if target else "另存" if self.dataset_id else "新建",
                                  "回收站变量":archived,"永久移除变量":sorted(plan.purged),
                                  "变量顺序":columns},dataset_id=target,sample_type=self.dataset_sample)
            self.dataset_id=self.store.key(info)
            self.dataset_name.blockSignals(True);self.dataset_name.setText(info["name"]);self.dataset_name.blockSignals(False)
            self.sample_type_button.setEnabled(False)
            self.saved_preview_id=info["id"];self.set_saved_actions(True)
            self.dataset_name.setReadOnly(True)
            self.set_save_buttons(False)
            self.save_status.setText(f"已保存“{info['name']}”。")
            self.host.dataset_saved(self,info)
        except Exception as exc:self.notify(str(exc))

    def use_saved_dataset(self):
        if self.saved_preview_id:self.host.finish_processing(self)

    def return_to_warehouse(self):
        if self.saved_preview_id:self.host.finish_processing(self,analyze=False)

