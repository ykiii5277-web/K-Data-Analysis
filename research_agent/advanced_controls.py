"""Expandable, method-specific controls for the analysis form."""
from math import ceil, log10

from PySide6.QtCore import Qt, QSignalBlocker, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QLabel, QLineEdit, QSpinBox, QToolButton, QVBoxLayout, QWidget

from .analysis_options import method_options
from .desktop_controls import ChoiceBox


class AdvancedParameters(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.selection = None
        self.controls = {}
        self.drafts = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        self.toggle = QToolButton()
        self.toggle.setText("更多参数设置")
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.toggle.setCheckable(True)
        layout.addWidget(self.toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        self.content = QWidget()
        content = QVBoxLayout(self.content)
        content.setContentsMargins(8, 0, 0, 2)
        note = QLabel("选填项留用默认值即可。标有必填的项目须按当前选项填写。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        content.addWidget(note)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setVerticalSpacing(8)
        content.addLayout(self.form)
        self.content.hide()
        layout.addWidget(self.content)
        self.toggle.toggled.connect(self.set_expanded)

    def set_expanded(self, expanded):
        self.content.setVisible(expanded)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def configure(self, kind, task):
        key = (kind, task)
        if key == self.selection:
            return
        if self.selection:
            self.drafts[self.selection] = self.values()
        self.selection = key
        self.controls.clear()
        while self.form.rowCount():
            self.form.removeRow(0)
        if not kind:
            return
        for spec in method_options(kind, task):
            value = self.drafts.get(key, {}).get(spec.key, spec.default)
            widget = self.control(spec, value)
            default = dict(spec.choices).get(spec.default, spec.default)
            if default is None:
                default = "自动"
            label = QLabel(f"{spec.label} · 选填，默认 {default}")
            label.setWordWrap(True)
            for control in (label, widget):
                control.setToolTip(spec.description)
            widget.setAccessibleName(spec.label)
            self.form.addRow(label, widget)
            self.controls[spec.key] = (spec, widget, label)
        self.update_dependencies()

    def control(self, spec, value):
        if spec.text:
            editor = QLineEdit(value)
            editor.setMaxLength(240)
            editor.textChanged.connect(self.input_changed)
            return editor
        if spec.choices:
            choice = ChoiceBox()
            for key, label in spec.choices:
                choice.addItem(label, key)
            choice.setCurrentIndex(next(index for index, (key, _) in enumerate(spec.choices) if key == value))
            choice.currentIndexChanged.connect(self.input_changed)
            return choice
        minimum, maximum = spec.bounds
        integer = isinstance(minimum, int)
        widget = QSpinBox() if integer else QDoubleSpinBox()
        if integer:
            step = 1
        else:
            decimals = max(3, ceil(-log10(minimum)) if 0 < minimum < 1 else 3)
            widget.setDecimals(decimals)
            step = 10 ** -min(decimals, 2) if minimum >= .001 else max(minimum, spec.default or minimum)
            widget.setSingleStep(step)
        widget.setRange(minimum - step if spec.nullable else minimum, maximum)
        if spec.nullable:
            widget.setSpecialValueText("自动 / 不限制")
        widget.setValue(widget.minimum() if value is None else value)
        widget.valueChanged.connect(self.input_changed)
        return widget

    def input_changed(self, *_):
        self.update_dependencies()
        self.changed.emit()

    def update_dependencies(self):
        if "feature_rule" in self.controls:
            count_mode = self.controls["feature_rule"][1].currentData() == "count"
            _, control, label = self.controls["max_features"]
            self.form.setRowVisible(control, count_mode)
            label.setText("候选特征数量 · 必填")
        if "bootstrap" in self.controls:
            bootstrap = self.controls["bootstrap"][1].currentData()
            control = self.controls["oob_score"][1]
            with_signals = control.blockSignals(True)
            if not bootstrap:
                control.setCurrentIndex(control.findData(False))
            control.blockSignals(with_signals)
            control.setEnabled(bool(bootstrap))
        if "ridge_solver" in self.controls:
            self.controls["tolerance"][1].setEnabled(self.controls["ridge_solver"][1].currentData() == "lsqr")
        if "kernel" in self.controls:
            kernel = self.controls["kernel"][1].currentData()
            self.controls["gamma"][1].setEnabled(kernel != "linear")
            self.controls["degree"][1].setEnabled(kernel == "poly")

    def values(self):
        values = {}
        for key, (spec, widget, _) in self.controls.items():
            if spec.choices:
                value = widget.currentData()
            elif spec.text:
                value = widget.text().strip()
            else:
                value = widget.value()
                if spec.nullable and value == widget.minimum():
                    value = None
            if value != spec.default:
                values[key] = value
        return values

    def set_values(self, settings):
        for key, (spec, widget, _) in self.controls.items():
            value = settings.get(key, spec.default)
            with QSignalBlocker(widget):
                if spec.choices:
                    widget.setCurrentIndex(widget.findData(value))
                elif spec.text:
                    widget.setText(value)
                else:
                    widget.setValue(widget.minimum() if value is None else value)
        self.update_dependencies()
