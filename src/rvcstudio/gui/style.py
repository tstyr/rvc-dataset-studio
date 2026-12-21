def stylesheet(dark: bool) -> str:
    background, sidebar, surface, border, ink, faint, accent = (
        ("#101825", "#131f2f", "#1a2a3e", "#33465c", "#ecf4fb", "#aec1d0", "#53d7c0")
        if dark
        else ("#eef3f5", "#e1ebef", "#ffffff", "#c2d1d9", "#172c3a", "#425b69", "#117867")
    )
    return f"""
    QWidget {{ background: {background}; color: {ink}; font-size: 13px; }}
    QWidget#sidebar {{ background: {sidebar}; }}
    QWidget#toolbar {{ background: {surface}; border-radius: 10px; }}
    QLabel#brand {{ font-size: 21px; font-weight: 700; background: transparent; }}
    QLabel#heading {{ font-size: 25px; font-weight: 700; }}
    QLabel#muted {{ color: {faint}; background: transparent; }}
    QLabel#status {{ color: {accent}; background: transparent; }}
    QFrame#divider {{ background: {border}; max-height: 1px; }}
    QListWidget, QPlainTextEdit, QTableWidget, QLineEdit, QComboBox, QDoubleSpinBox {{
        background: {surface}; border: 1px solid {border}; border-radius: 7px;
        padding: 5px; selection-background-color: {accent}; selection-color: {background};
    }}
    QListWidget#navigation {{ background: {sidebar}; border: none; outline: none; }}
    QListWidget#navigation::item {{ margin: 2px 0; padding: 9px 10px; border-radius: 7px; }}
    QListWidget#navigation::item:selected {{ color: {ink}; background: {surface}; }}
    QHeaderView::section {{ background: {sidebar}; border: none; padding: 7px; color: {ink}; }}
    QAbstractItemView::item {{ padding: 4px; }}
    QPushButton {{ background: {surface}; color: {ink}; border: 1px solid {border};
                   border-radius: 7px; padding: 7px 10px; }}
    QPushButton:hover {{ border-color: {accent}; }}
    QPushButton#primary {{ background: {accent}; color: {background}; font-weight: 700; }}
    QPushButton:disabled {{ color: {faint}; }}
    QProgressBar {{ border: 1px solid {border}; border-radius: 6px; text-align: center; }}
    QProgressBar::chunk {{ background: {accent}; border-radius: 6px; }}
    QSplitter::handle {{ background: {border}; }}
    """
