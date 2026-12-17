"""Test léger d'instanciation headless de l'interface PySide6 (main.py).

Exécution :
    python -m unittest tests/test_step4_ui.py -v
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

HAS_UI_DEPS = (
    importlib.util.find_spec("PySide6") is not None
    and importlib.util.find_spec("yaml") is not None
)


class TestMainWindowHeadless(unittest.TestCase):
    """Vérifie le chargement de MainWindow en mode offscreen."""

    @unittest.skipUnless(HAS_UI_DEPS, "PySide6 ou PyYAML absent dans l'environnement courant")
    def test_instantiate_main_window_offscreen(self) -> None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        import main as app_main

        app = QApplication.instance() or QApplication([])
        window = app_main.MainWindow()
        self.assertEqual(window.tabs.count(), 4)
        self.assertFalse(window.chk_silence_trim.isChecked())
        self.assertFalse(window.spin_silence_min.isEnabled())
        window.chk_silence_trim.setChecked(True)
        self.assertTrue(window.spin_silence_min.isEnabled())
        window.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
