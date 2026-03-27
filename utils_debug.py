# src/artifact_app/utils_debug.py
from PySide6.QtGui import QPainter, QPen, QFont
from PySide6.QtCore import QPoint

def stamp_text(pixmap, text: str):
    out = pixmap.copy()
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(); pen.setWidth(2)
    p.setPen(pen)
    f = QFont(); f.setPointSize(16); f.setBold(True)
    p.setFont(f)
    p.drawText(QPoint(12, 24), text)  # כיתוב בפינה שמאלית-עליונה
    p.end()
    return out
