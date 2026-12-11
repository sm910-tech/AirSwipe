"""Dark theme with cyan / green accents."""
BG = "#0A0E13"
PANEL = "#111821"
PANEL_ALT = "#16202B"
BORDER = "#1F2B38"
TEXT = "#E6EDF3"
MUTED = "#A9B8CA"
CYAN = "#22D3EE"
GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#F87171"
GREY = "#64748B"
FONT = '"Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif'

STYLESHEET = f"""
* {{ font-family: {FONT}; font-size: 13px; color: {TEXT}; }}
QMainWindow {{ background: {BG}; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 22px; font-weight: 700; letter-spacing: 0.5px; }}
QLabel#subtitle, QLabel#muted {{ color: {MUTED}; }}
QLabel#sectionTitle {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1.4px; }}
QLabel#value {{ color: {CYAN}; font-weight: 600; }}
QLabel#metric {{ font-size: 15px; font-weight: 600; }}
QLabel#error {{ color: {RED}; }}
QLabel#toast {{ color: {GREEN}; font-weight: 600; }}
QPushButton {{ background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.22); border-radius: 12px;
               padding: 9px 14px; font-weight: 600; }}
QPushButton:hover {{ background: rgba(255,255,255,0.16); border-color: rgba(34,211,238,0.85); }}
QPushButton:pressed {{ background: rgba(255,255,255,0.05); }}
QPushButton:disabled {{ color: rgba(230,237,243,0.38); background: rgba(255,255,255,0.04); border-color: rgba(255,255,255,0.08); }}
QPushButton#primary {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {CYAN}, stop:1 {GREEN});
                       color: #04222B; border: none; padding: 12px 16px; font-size: 14px; }}
QPushButton#primary:hover {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #67E8F9, stop:1 #6EE7B7); }}
QPushButton#danger {{ background: {RED}; color: #2A0A0A; border: none; padding: 12px 16px; font-size: 14px; }}
QComboBox {{ background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.22); border-radius: 10px; padding: 6px 10px; }}
QComboBox:hover {{ border-color: rgba(34,211,238,0.85); }}
QComboBox QAbstractItemView {{ background: #101a2b; border: 1px solid rgba(255,255,255,0.2);
                               selection-background-color: {CYAN}; selection-color: #04222B; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QSlider::groove:horizontal {{ height: 6px; background: rgba(255,255,255,0.14); border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {CYAN}; border-radius: 3px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -5px 0; border-radius: 8px;
                              background: {TEXT}; border: 2px solid {CYAN}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.3);
                        background: rgba(255,255,255,0.08); }}
QCheckBox::indicator:checked {{ background: {CYAN}; border-color: {CYAN}; }}
QScrollArea, QWidget#panel {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {CYAN}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QStatusBar {{ background: rgba(5,10,20,0.9); color: {MUTED}; }}
"""
