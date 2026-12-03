"""Small, theme-aware indicators on the next action in a workflow."""
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QWidget


class NextActionLight(QWidget):
    def __init__(self, button):
        super().__init__(button)
        self.setFixedSize(13, 15)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        button.installEventFilter(self)
        self.reposition()

    def reposition(self):
        self.move(max(0, self.parentWidget().width()-15), 1)
        self.raise_()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.reposition()
        return False

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(self.parentWidget().palette().buttonText().color(), 1.3))
            painter.setBrush(self.palette().highlight().color().lighter(165))
            painter.drawEllipse(3, 1, 7, 8)
            painter.drawLine(5, 10, 8, 10)
            painter.drawLine(5, 12, 8, 12)


def guide_button(button, active=True):
    if not hasattr(button, "_next_action_light"):
        button._next_action_light = NextActionLight(button)
    button._next_action_light.setVisible(active)
