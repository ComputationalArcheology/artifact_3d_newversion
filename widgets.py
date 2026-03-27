# src/artifact_app/gui/widgets.py
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton
from PySide6.QtWidgets import QToolButton
from PySide6.QtCore import Qt


class ArtifactToolButton(QToolButton):
    """
    כפתור תפריט נפתח (QToolButton) עם עיצוב Artifact:
    - צבע אפור-כחלחל
    - עיגול פינות
    - טקסט נקי
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        if text:
            self.setText(text)

        self.setCursor(Qt.PointingHandCursor)
        self.setPopupMode(QToolButton.InstantPopup)
        self.setMinimumHeight(30)

        self.setStyleSheet("""
            QToolButton {
                background-color: #E5E7EB;
                color: #111827;
                border-radius: 8px;
                padding: 6px 14px;
                border: 1px solid #CBD5E1;
                font-size: 15px;
                font-weight: 500;
            }
            QToolButton:hover {
                background-color: #D1D5DB;
                border-color: #94A3B8;
            }
            QToolButton:pressed {
                background-color: #9CA3AF;
                border-color: #6B7280;
            }
        """)


class ArtifactButton(QPushButton):
    """
    כפתור "ברירת מחדל" ל-Artifact:
    - צבע אפור-כחלחל עדין
    - פינות מעוגלות בעדינות
    - טקסט קצת יותר גדול וקריא
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)

        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(30)   # גובה בסיסי
        # self.setFixedHeight(30)   # אם תרצה גובה קבוע

        self.setStyleSheet("""
            QPushButton {
                background-color: #E5E7EB;      /* אפור בהיר */
                color: #111827;                 /* כמעט שחור */
                border-radius: 8px;             /* עיגול פינות */
                padding: 6px 14px;              /* גובה/רוחב פנימיים */
                border: 1px solid #CBD5E1;      /* מסגרת דקה */
                font-size: 11px;                /* גודל טקסט */
                font-weight: 500;               /* קצת מודגש */
            }
            QPushButton:hover {
                background-color: #D1D5DB;      /* טיפה יותר כהה בהובר */
                border-color: #94A3B8;
            }
            QPushButton:pressed {
                background-color: #9CA3AF;      /* במצב לחוץ */
                border-color: #6B7280;
            }
            QPushButton:disabled {
                background-color: #F3F4F6;
                color: #9CA3AF;
                border-color: #E5E7EB;
            }
        """)
