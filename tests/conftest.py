"""Share one QApplication across graph tests, including background layout work."""
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def graph_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtCore import QThreadPool
    from PyQt5.QtGui import QFont, QFontDatabase
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    # Windows' offscreen backend can have an empty font database. Exercise real
    # text geometry as well as scene structure when a system font is available.
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf"
    if not QFontDatabase().families() and font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if families:
            app.setFont(QFont(families[0], 9))
    yield app
    QThreadPool.globalInstance().waitForDone()
    app.processEvents()
