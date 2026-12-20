"""Point d'entrée desktop PySide6 de DeRushLab — Thème Studio Sombre NLE.

Connecte les 4 vues de l'interface (Source & File d'attente, Transcription & Recherche,
Fil Rouge Scénaristique, Montage / Jump Cut & Exports) aux modules ``core/`` via
des workers ``QThread`` pour éviter tout gel de l'interface.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QPainter,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.audio_extract import extract_and_analyze_audio
from core.exporters import export_all, export_subtitles
from core.hardware_scan import (
    install_cuda_runtime_dlls,
    register_cuda_directory,
    scan_hardware,
)
from core.ingest import (
    atomic_write_json,
    ingest_source,
    is_url,
    load_config,
    load_project_state,
    probe_media,
    resolve_ffmpeg_binaries,
)
from core.story_engine import (
    LLM_PROVIDERS,
    STORY_SKELETON_FILENAME,
    build_clean_derush,
    build_multi_project_story_skeleton,
    build_story_skeleton,
    generate_youtube_chapters,
    list_available_models,
    load_story_arc_preset,
    normalize_story_arc,
)
from core.local_llm import (
    DEFAULT_PORT as LOCAL_LLM_PORT,
    LOCAL_LLM_DIR,
    LOCAL_MODELS,
    LocalLlamaServer,
    download_llama_server,
    download_model as download_local_model,
    get_model_path as get_local_model_path,
    is_model_downloaded as is_local_model_downloaded,
    recommend_local_model,
    resolve_llama_server_bin,
)
from core.transcriber import TRANSCRIPT_INDEX_FILENAME, format_timecode, transcribe_project
from core.updater import (
    GITHUB_REPO,
    ReleaseInfo,
    check_latest_release,
    download_update_installer,
    get_changelog_for_version,
    is_newer_version,
    launch_installer,
    load_user_prefs,
    save_user_prefs,
)
from core.visual_analyzer import analyze_video_visuals

APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
DEFAULT_CONFIG_PATH = (
    APP_DIR / "config.yaml"
    if (APP_DIR / "config.yaml").is_file()
    else BUNDLE_DIR / "config.yaml"
)


USER_CUDA_DIR = Path(os.environ.get("LOCALAPPDATA", str(APP_DIR))) / "DeRushLab" / "nvidia_cuda"


def _get_cuda_search_dirs() -> list[Path]:
    return [USER_CUDA_DIR, APP_DIR / "nvidia_cuda", BUNDLE_DIR / "nvidia_cuda"]


def _register_cuda_dll_dirs() -> None:
    """Enregistre les dossiers ``nvidia_cuda`` pour que ctranslate2 trouve cublas64_12.dll."""
    for cuda_dir in _get_cuda_search_dirs():
        register_cuda_directory(cuda_dir)


_register_cuda_dll_dirs()

WHISPER_MODELS: tuple[tuple[str, str], ...] = (
    ("tiny", "tiny — Test instantané"),
    ("base", "base — Ultra rapide (brouillon)"),
    ("small", "small — Rapide & équilibré (recommandé CPU)"),
    ("medium", "medium — Haute précision (CPU récent / GPU)"),
    ("large-v3", "large-v3 — Qualité max (GPU CUDA recommandé)"),
    ("large-v3-turbo", "large-v3-turbo — Très précis & rapide"),
)

MODEL_SPEED_FACTORS: dict[str, tuple[float, float, float]] = {
    "tiny": (0.10, 0.16, 0.02),
    "base": (0.15, 0.25, 0.03),
    "small": (0.30, 0.50, 0.05),
    "medium": (0.70, 1.20, 0.08),
    "large-v3": (1.50, 2.50, 0.12),
    "large-v3-turbo": (0.45, 0.80, 0.05),
}

FONT_SIZE_PRESETS: tuple[tuple[str, str, int], ...] = (
    ("small", "Petite", 11),
    ("normal", "Normale", 13),
    ("large", "Grande", 16),
)


UI_THEMES: tuple[tuple[str, str], ...] = (
    ("studio_nle", "Studio NLE"),
    ("emerald", "Émeraude"),
    ("amber", "Ambre Studio"),
    ("violet", "Néon Violet"),
    ("light", "Clair Moderne"),
)

_THEME_PALETTE_MAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "emerald": (
        ("#141519", "#0E1116"),
        ("#1B1D24", "#141A23"),
        ("#121318", "#0B0E13"),
        ("#171920", "#10161F"),
        ("#1E2028", "#161E29"),
        ("#2D313E", "#223042"),
        ("#2A2D38", "#223042"),
        ("#252833", "#1C2634"),
        ("#252A38", "#15322A"),
        ("#2E3240", "#243447"),
        ("#272A34", "#1C2634"),
        ("#363A48", "#2B3A4E"),
        ("#3F4454", "#32445B"),
        ("#323644", "#2B3A4E"),
        ("#1C1E26", "#131922"),
        ("#262934", "#1D2836"),
        ("#2563EB", "#10B981"),
        ("#1D4ED8", "#059669"),
        ("#3B82F6", "#34D399"),
        ("#1E3A5F", "#0D3B2E"),
        ("#60A5FA", "#6EE7B7"),
        ("#93C5FD", "#A7F3D0"),
    ),
    "amber": (
        ("#141519", "#151210"),
        ("#1B1D24", "#1E1915"),
        ("#121318", "#100D0B"),
        ("#171920", "#191512"),
        ("#1E2028", "#241E19"),
        ("#2D313E", "#3A3027"),
        ("#2A2D38", "#3A3027"),
        ("#252833", "#2C241E"),
        ("#252A38", "#3A2B18"),
        ("#2E3240", "#3F332A"),
        ("#272A34", "#2C241E"),
        ("#363A48", "#46392E"),
        ("#3F4454", "#554538"),
        ("#323644", "#46392E"),
        ("#1C1E26", "#1B1714"),
        ("#262934", "#2E2620"),
        ("#2563EB", "#F59E0B"),
        ("#1D4ED8", "#D97706"),
        ("#3B82F6", "#FBBF24"),
        ("#1E3A5F", "#3D2A12"),
        ("#60A5FA", "#FCD34D"),
        ("#93C5FD", "#FDE68A"),
    ),
    "violet": (
        ("#141519", "#110F18"),
        ("#1B1D24", "#191525"),
        ("#121318", "#0C0A12"),
        ("#171920", "#141120"),
        ("#1E2028", "#201B2E"),
        ("#2D313E", "#322A48"),
        ("#2A2D38", "#322A48"),
        ("#252833", "#262038"),
        ("#252A38", "#2E214F"),
        ("#2E3240", "#362E4E"),
        ("#272A34", "#262038"),
        ("#363A48", "#3E345A"),
        ("#3F4454", "#4C406E"),
        ("#323644", "#3E345A"),
        ("#1C1E26", "#171422"),
        ("#262934", "#2A243B"),
        ("#2563EB", "#8B5CF6"),
        ("#1D4ED8", "#7C3AED"),
        ("#3B82F6", "#A78BFA"),
        ("#1E3A5F", "#2B1D4A"),
        ("#60A5FA", "#C4B5FD"),
        ("#93C5FD", "#DDD6FE"),
    ),
    "light": (
        ("#141519", "#F3F4F6"),
        ("#1B1D24", "#FFFFFF"),
        ("#121318", "#FFFFFF"),
        ("#171920", "#F9FAFB"),
        ("#1E2028", "#FFFFFF"),
        ("#2D313E", "#D1D5DB"),
        ("#2A2D38", "#E5E7EB"),
        ("#252833", "#EFF6FF"),
        ("#252A38", "#DBEAFE"),
        ("#2E3240", "#CBD5E1"),
        ("#272A34", "#F3F4F6"),
        ("#363A48", "#CBD5E1"),
        ("#3F4454", "#94A3B8"),
        ("#323644", "#E5E7EB"),
        ("#1C1E26", "#F9FAFB"),
        ("#262934", "#E5E7EB"),
        ("#E5E7EB", "#111827"),
        ("#F9FAFB", "#111827"),
        ("#F3F4F6", "#1F2937"),
        ("#D1D5DB", "#374151"),
        ("#9CA3AF", "#4B5563"),
        ("#1E3A5F", "#BFDBFE"),
        ("#93C5FD", "#1D4ED8"),
    ),
}


def build_studio_qss(base_px: int = 13, theme: str = "studio_nle") -> str:
    """Retourne la feuille de style adaptée à la taille de police et au thème choisis."""
    sub_px = max(10, base_px - 2)
    title_px = base_px + 2
    brand_px = base_px + 5
    qss = (
        STUDIO_NLE_QSS
        .replace("font-size: 13px;", f"font-size: {base_px}px;")
        .replace("font-size: 18px;", f"font-size: {brand_px}px;")
        .replace("font-size: 11px;", f"font-size: {sub_px}px;")
        .replace("font-size: 15px;", f"font-size: {title_px}px;")
    )
    palette = _THEME_PALETTE_MAPS.get(theme)
    if palette:
        for i, (old_hex, _new_hex) in enumerate(palette):
            qss = qss.replace(old_hex, f"__TH_{i}__").replace(old_hex.lower(), f"__TH_{i}__")
        for i, (_old_hex, new_hex) in enumerate(palette):
            qss = qss.replace(f"__TH_{i}__", new_hex)
    if theme == "light":
        qss += """
#NavButton:checked {
    color: #1D4ED8;
}
QProgressBar {
    color: #111827;
}
QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    color: #111827;
    selection-background-color: #DBEAFE;
    selection-color: #1D4ED8;
}
"""
    return qss

STUDIO_NLE_QSS = """
QMainWindow, QWidget {
    background-color: #141519;
    color: #E5E7EB;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QLabel, QRadioButton, QCheckBox {
    background-color: transparent;
    spacing: 8px;
}
QRadioButton::indicator {
    width: 16px;
    height: 16px;
    border-radius: 9px;
    border: 2px solid #6B7280;
    background-color: #121318;
}
QRadioButton::indicator:hover {
    border-color: #3B82F6;
}
QRadioButton::indicator:checked {
    border: 2px solid #3B82F6;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.45, fx:0.5, fy:0.5,
        stop:0 #FFFFFF, stop:0.55 #FFFFFF, stop:0.6 #3B82F6, stop:1 #3B82F6
    );
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid #6B7280;
    background-color: #121318;
}
QCheckBox::indicator:hover {
    border-color: #3B82F6;
}
QCheckBox::indicator:checked {
    border: 2px solid #3B82F6;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.45, fx:0.5, fy:0.5,
        stop:0 #FFFFFF, stop:0.55 #FFFFFF, stop:0.6 #3B82F6, stop:1 #3B82F6
    );
}
#Sidebar {
    background-color: #1B1D24;
    border-right: 1px solid #2A2D38;
}
#BrandTitle {
    font-size: 18px;
    font-weight: 700;
    color: #F9FAFB;
}
#BrandSub {
    font-size: 11px;
    color: #9CA3AF;
}
#Card {
    background-color: #1E2028;
    border: 1px solid #2D313E;
    border-radius: 10px;
}
#SectionTitle {
    font-size: 15px;
    font-weight: 600;
    color: #F3F4F6;
}
#NavButton {
    text-align: left;
    padding: 10px 14px;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 6px;
    background-color: transparent;
    color: #9CA3AF;
    font-weight: 600;
}
#NavButton:hover {
    background-color: #252833;
    color: #F3F4F6;
}
#NavButton:checked {
    background-color: #252A38;
    border-left: 3px solid #3B82F6;
    color: #FFFFFF;
}
QLineEdit, QComboBox, QDoubleSpinBox, QPlainTextEdit, QListWidget {
    background-color: #121318;
    border: 1px solid #2E3240;
    border-radius: 6px;
    padding: 6px 10px;
    color: #F3F4F6;
    selection-background-color: #3B82F6;
}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {
    border: 1px solid #3B82F6;
}
QPushButton {
    background-color: #272A34;
    border: 1px solid #363A48;
    border-radius: 6px;
    padding: 7px 14px;
    color: #F3F4F6;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #323644;
}
QPushButton:disabled {
    background-color: #1C1E26;
    color: #6B7280;
    border-color: #262934;
}
#PrimaryButton {
    background-color: #3B82F6;
    border: 1px solid #2563EB;
    color: #FFFFFF;
    font-weight: 600;
    padding: 10px 18px;
}
#PrimaryButton:hover {
    background-color: #2563EB;
}
#PrimaryButton:disabled {
    background-color: #1E3A5F;
    color: #93C5FD;
    border-color: #1E3A5F;
}
#PauseButton {
    background-color: #272A34;
    border: 1px solid #3F4454;
    color: #F3F4F6;
    font-weight: 600;
    padding: 10px 16px;
}
#PauseButton:hover {
    background-color: #323644;
    border-color: #F59E0B;
}
#PauseButton[paused="true"] {
    background-color: #064E3B;
    border-color: #10B981;
    color: #ECFDF5;
}
QProgressBar {
    background-color: #121318;
    border: 1px solid #2E3240;
    border-radius: 8px;
    text-align: center;
    color: #FFFFFF;
    font-weight: 600;
    min-height: 26px;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 7px;
}
QTableWidget {
    background-color: #121318;
    alternate-background-color: #171920;
    border: 1px solid #2E3240;
    border-radius: 8px;
    gridline-color: #262934;
}
QHeaderView::section {
    background-color: #1E2028;
    color: #D1D5DB;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #2E3240;
    font-weight: 600;
}
"""


def _parse_timecode_to_seconds(tc: str) -> float | None:
    parts = tc.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        hours, minutes, secs = int(parts[0]), int(parts[1]), float(parts[2])
        if hours < 0 or minutes < 0 or secs < 0:
            return None
        return round(hours * 3600 + minutes * 60 + secs, 3)
    except ValueError:
        return None


def _format_mm_ss(seconds: float) -> str:
    secs = max(0, int(seconds))
    hours, rem = divmod(secs, 3600)
    mins, s = divmod(rem, 60)
    return f"{hours:02d}:{mins:02d}:{s:02d}" if hours else f"{mins:02d}:{s:02d}"


def _format_human_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    mins, s = divmod(rem, 60)
    if hours > 0:
        return f"{hours} h {mins:02d} min"
    if mins > 0:
        return f"{mins} min {s:02d} sec" if s > 0 else f"{mins} min"
    return f"{s} sec"


def _make_pause_icon(color: str = "#F3F4F6") -> QIcon:
    pm = QPixmap(16, 16)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawRoundedRect(QRectF(3.0, 2.5, 3.5, 11.0), 1.0, 1.0)
    painter.drawRoundedRect(QRectF(9.5, 2.5, 3.5, 11.0), 1.0, 1.0)
    painter.end()
    return QIcon(pm)


def _make_play_icon(color: str = "#ECFDF5") -> QIcon:
    pm = QPixmap(16, 16)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    triangle = QPolygonF([QPointF(4.0, 2.5), QPointF(13.0, 8.0), QPointF(4.0, 13.5)])
    painter.drawPolygon(triangle)
    painter.end()
    return QIcon(pm)


class SplashScreen(QWidget):
    """Animation de démarrage (fondu) avec le logo DeRushLab."""

    finished = Signal()

    def __init__(self, logo_path: Path, version: str) -> None:
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(360, 260)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #141519; border: 1px solid #2D313E; border-radius: 16px; }"
        )
        layout = QVBoxLayout(card)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(10)

        if logo_path.is_file():
            lbl_logo = QLabel()
            lbl_logo.setStyleSheet("background: transparent; border: none;")
            lbl_logo.setAlignment(Qt.AlignCenter)
            lbl_logo.setPixmap(
                QPixmap(str(logo_path)).scaled(
                    112, 112, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            layout.addWidget(lbl_logo)

        lbl_name = QLabel("DeRushLab")
        lbl_name.setAlignment(Qt.AlignCenter)
        lbl_name.setStyleSheet(
            "background: transparent; border: none; color: #F9FAFB; font-size: 22px; font-weight: 700;"
        )
        layout.addWidget(lbl_name)

        lbl_sub = QLabel(f"Studio NLE • v{version}")
        lbl_sub.setAlignment(Qt.AlignCenter)
        lbl_sub.setStyleSheet(
            "background: transparent; border: none; color: #10B981; font-size: 12px; font-weight: 600;"
        )
        layout.addWidget(lbl_sub)
        outer.addWidget(card)

        self.setWindowOpacity(0.0)
        self._fade_in = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_in.setDuration(420)
        self._fade_in.setStartValue(0.0)
        self._fade_in.setEndValue(1.0)
        self._fade_in.setEasingCurve(QEasingCurve.OutCubic)
        self._fade_in.finished.connect(self._hold_then_fade_out)

        self._fade_out = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_out.setDuration(350)
        self._fade_out.setStartValue(1.0)
        self._fade_out.setEndValue(0.0)
        self._fade_out.setEasingCurve(QEasingCurve.InCubic)
        self._fade_out.finished.connect(self._on_done)

    def start(self) -> None:
        self.show()
        self._fade_in.start()

    def _hold_then_fade_out(self) -> None:
        QTimer.singleShot(550, self._fade_out.start)

    def _on_done(self) -> None:
        self.close()
        self.finished.emit()


def _resolve_ffplay(config: dict[str, Any]) -> str | None:
    raw = str(config.get("ffmpeg_path") or config.get("app", {}).get("ffmpeg_path") or "").strip()
    if raw:
        path = Path(raw).expanduser()
        folder = path if path.is_dir() else path.parent
        for name in ("ffplay.exe", "ffplay"):
            candidate = folder / name
            if candidate.is_file():
                return str(candidate)
    bundled_dir = APP_DIR / "ffmpeg"
    if bundled_dir.is_dir():
        for name in ("ffplay.exe", "ffplay"):
            candidate = bundled_dir / name
            if candidate.is_file():
                return str(candidate)
    return shutil.which("ffplay")


class DerushWorker(QThread):
    """Worker asynchrone gérant un média ou une file d'attente complète."""

    progress = Signal(int, str)
    eta_updated = Signal(str)
    step_status = Signal(str, str)
    log = Signal(str)
    project_completed = Signal(dict)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        sources: list[str],
        config: dict[str, Any],
        project_id: str | None = None,
        *,
        detect_silences: bool = False,
        diarization: bool = False,
        analyze_visuals: bool = False,
    ) -> None:
        super().__init__()
        self.sources = list(sources)
        self.config = copy.deepcopy(config)
        self.project_id = project_id or None
        self.detect_silences = detect_silences
        self.diarization = diarization
        self.analyze_visuals = analyze_visuals
        self._pause_event = threading.Event()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def run(self) -> None:
        try:
            total_items = len(self.sources)
            last_state: dict[str, Any] = {}
            completed_dirs: list[str] = []

            for item_idx, source in enumerate(self.sources, start=1):
                prefix = f"[{item_idx}/{total_items}] " if total_items > 1 else ""
                item_project_id = self.project_id if total_items == 1 else None

                self.step_status.emit("ingestion", "En cours")
                self.progress.emit(5, f"{prefix}Ingestion de la source...")
                self.log.emit(f"{prefix}[Ingestion] Source : {source}")

                def _dl_hook(info: dict[str, Any]) -> None:
                    pct = info.get("percent")
                    if pct is not None:
                        mapped = min(25, 5 + int(pct * 0.20))
                        self.progress.emit(mapped, f"{prefix}Téléchargement : {pct:.1f}%")

                state = ingest_source(
                    source,
                    self.config,
                    project_id=item_project_id,
                    progress_callback=_dl_hook,
                )
                project_dir = state["project_dir"]
                total_duration_sec = float(state.get("source", {}).get("duration_sec") or 0.0)
                self.step_status.emit("ingestion", "OK")
                self.progress.emit(25, f"{prefix}Ingestion terminée ({format_timecode(total_duration_sec)})")
                self.log.emit(f"{prefix}[Ingestion] Projet prêt : {project_dir}")

                self.step_status.emit("audio", "En cours")
                self.progress.emit(26, f"{prefix}Extraction audio 16 kHz mono...")
                last_audio_log = {"extract_wav": -10.0, "silencedetect": -20.0}

                def _audio_hook(info: dict[str, Any]) -> None:
                    phase = info["phase"]
                    pct = float(info["percent"])
                    cur_tc = format_timecode(info["current_sec"])
                    tot_tc = format_timecode(info["total_sec"])
                    if phase == "extract_wav":
                        mapped = 26 + int(pct * 0.19)
                        self.progress.emit(mapped, f"{prefix}Extraction WAV : {pct:.0f}% ({cur_tc} / {tot_tc})")
                        if pct - last_audio_log["extract_wav"] >= 10.0 or pct >= 100.0:
                            last_audio_log["extract_wav"] = pct
                            self.log.emit(f"{prefix}[Audio] Extraction WAV : {pct:.0f}% ({cur_tc} / {tot_tc})")
                    elif phase == "silencedetect":
                        mapped = 45 + int(pct * 0.10)
                        self.progress.emit(mapped, f"{prefix}Détection des silences : {pct:.0f}% ({cur_tc} / {tot_tc})")
                        if pct - last_audio_log["silencedetect"] >= 20.0 or pct >= 100.0:
                            last_audio_log["silencedetect"] = pct
                            self.log.emit(f"{prefix}[Audio] Silences : {pct:.0f}% ({cur_tc} / {tot_tc})")

                audio_res = extract_and_analyze_audio(
                    project_dir,
                    self.config,
                    detect_silences_enabled=self.detect_silences,
                    progress_callback=_audio_hook,
                )
                total_duration_sec = float(audio_res.get("duration_sec") or total_duration_sec or 0.0)
                self.step_status.emit("audio", "OK")
                self.progress.emit(55, f"{prefix}Audio prêt. Préparation de Whisper...")
                self.log.emit(
                    f"{prefix}[Audio] Piste extraite ({format_timecode(total_duration_sec)}, "
                    f"détection silences={'oui' if self.detect_silences else 'non'})."
                )

                self.step_status.emit("transcription", "En cours")
                self.progress.emit(56, f"{prefix}Chargement du modèle Whisper...")
                transcribe_start = time.monotonic()
                last_log_t = {"t": 0.0}

                def _status_hook(msg: str) -> None:
                    self.progress.emit(57, f"{prefix}{msg}")
                    self.log.emit(f"{prefix}[Transcription] {msg}")

                def _seg_hook(seg: dict[str, Any]) -> None:
                    end_sec = float(seg["end_sec"])
                    if total_duration_sec > 0:
                        ratio = min(1.0, max(0.0, end_sec / total_duration_sec))
                        mapped = min(99, 58 + int(ratio * 41))
                        elapsed = time.monotonic() - transcribe_start
                        eta_txt = ""
                        if ratio >= 0.02 and elapsed > 2.0:
                            eta_sec = elapsed * (1.0 - ratio) / ratio
                            eta_human = _format_human_duration(eta_sec)
                            self.eta_updated.emit(f"Temps restant : ~{eta_human}")
                            eta_txt = f" | ~{eta_human} restant"
                        self.progress.emit(
                            mapped,
                            f"{prefix}Transcription : {ratio * 100:.1f}% ({seg['end_tc']} / {format_timecode(total_duration_sec)}{eta_txt}) — #{seg['segment_id']}",
                        )
                    else:
                        self.progress.emit(75, f"{prefix}Transcription segment #{seg['segment_id']}")

                    now = time.monotonic()
                    if seg["segment_id"] == 1 or now - last_log_t["t"] >= 2.5:
                        last_log_t["t"] = now
                        preview = seg["text"][:70] + ("..." if len(seg["text"]) > 70 else "")
                        self.log.emit(f"{prefix}[Transcription] #{seg['segment_id']} [{seg['start_tc']} → {seg['end_tc']}] {preview}")

                transcript = transcribe_project(
                    project_dir,
                    self.config,
                    diarization=self.diarization,
                    progress_callback=_seg_hook,
                    status_callback=_status_hook,
                    pause_check=self.is_paused,
                )
                self.step_status.emit("transcription", "OK")
                self.log.emit(f"{prefix}[Transcription] Terminé : {transcript.get('segment_count', 0)} segments indexés.")

                if self.analyze_visuals:
                    self.progress.emit(95, f"{prefix}Analyse visuelle (plans & B-roll)...")
                    vis_res = analyze_video_visuals(
                        project_dir,
                        self.config,
                        progress_callback=lambda p, m: self.log.emit(f"{prefix}[Visuel] {m}"),
                    )
                    self.log.emit(f"{prefix}[Visuel] {vis_res.get('scene_count', 0)} plans visuels indexés.")

                last_state = load_project_state(project_dir)
                completed_dirs.append(str(project_dir))
                self.project_completed.emit(last_state)

            if last_state:
                last_state["batch_project_dirs"] = completed_dirs
            self.progress.emit(100, "Dérushage & transcription terminés.")
            self.finished_ok.emit(last_state)
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelsFetchWorker(QThread):
    """Worker asynchrone : récupère les modèles accessibles par une clé API LLM."""

    finished_ok = Signal(str, list)

    def __init__(self, provider: str, api_key: str, base_url: str | None = None) -> None:
        super().__init__()
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url

    def run(self) -> None:
        models = list_available_models(self.provider, self.api_key, base_url=self.base_url)
        self.finished_ok.emit(self.provider, models)


class LocalModelDownloadWorker(QThread):
    """Worker asynchrone : installe ``llama-server.exe`` (si absent) et/ou télécharge un modèle GGUF."""

    progress = Signal(str, int, int)
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(self, model_key: str, *, need_server: bool = False, need_model: bool = True, prefer_gpu: bool = True) -> None:
        super().__init__()
        self.model_key = model_key
        self.need_server = need_server
        self.need_model = need_model
        self.prefer_gpu = prefer_gpu

    def run(self) -> None:
        try:
            dest_str = ""
            if self.need_server:
                bin_path = download_llama_server(
                    prefer_gpu=self.prefer_gpu,
                    progress_callback=lambda done, total: self.progress.emit("llama-server", done, total),
                )
                dest_str = str(bin_path)
            if self.need_model:
                dest = download_local_model(
                    self.model_key,
                    progress_callback=lambda done, total: self.progress.emit(self.model_key, done, total),
                )
                dest_str = str(dest)
            self.finished_ok.emit(self.model_key, dest_str)
        except Exception as exc:
            self.failed.emit(str(exc))


class StoryWorker(QThread):
    """Worker asynchrone : structuration narrative via ``story_engine.py``."""

    log = Signal(str)
    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        project_dir: str,
        config: dict[str, Any],
        story_arc: dict[str, Any],
        priority_keywords: list[str] | None = None,
        include_broll: bool = True,
        force_deterministic: bool = False,
        project_dirs: list[str] | None = None,
        clean_derush: bool = False,
    ) -> None:
        super().__init__()
        self.project_dir = project_dir
        self.project_dirs = [str(p) for p in (project_dirs or [project_dir]) if p]
        self.config = copy.deepcopy(config)
        self.story_arc = copy.deepcopy(story_arc)
        self.priority_keywords = list(priority_keywords or [])
        self.include_broll = include_broll
        self.force_deterministic = force_deterministic
        self.clean_derush = clean_derush

    def run(self) -> None:
        try:
            if self.clean_derush:
                self.log.emit("[Dérush Propre] Suppression des silences, hésitations et répétitions...")
                skeleton = build_clean_derush(
                    self.project_dir,
                    self.config,
                    derush_profile="speech_clean",
                    progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                )
                self.progress.emit(100, "terminé")
                self.log.emit(
                    f"[Dérush Propre] Terminé : {skeleton.get('plan_count', 0)} plans conservés "
                    f"({skeleton.get('removed_repeats_count', 0)} répétitions, "
                    f"{skeleton.get('removed_hesitations_count', 0)} hésitations, "
                    f"{skeleton.get('removed_silences_count', 0)} silences retirés)."
                )
                self.finished_ok.emit(skeleton)
                return
            if self.force_deterministic:
                llm_cfg = self.config.setdefault("llm", {})
                llm_cfg["api_key"] = ""
                llm_cfg["api_key_env"] = "__DISABLED_FOR_OFFLINE_MODE__"

            local_server: LocalLlamaServer | None = None
            llm_cfg = self.config.setdefault("llm", {})
            if not self.force_deterministic and str(llm_cfg.get("provider") or "").lower() == "local":
                model_key = str(llm_cfg.get("model") or "qwen-2.5-7b").strip()
                if model_key not in LOCAL_MODELS:
                    model_key = "qwen-2.5-7b"
                server_bin = resolve_llama_server_bin(APP_DIR)
                if server_bin is None:
                    raise RuntimeError(
                        f"llama-server.exe introuvable. Placez-le dans : {LOCAL_LLM_DIR}"
                    )
                model_path = get_local_model_path(model_key)
                if not model_path.is_file():
                    raise RuntimeError(
                        f"Modèle local '{model_key}' non téléchargé. Cliquez sur « Télécharger modèle »."
                    )
                self.log.emit(f"[IA Locale] Démarrage de llama-server ({model_key})...")
                local_server = LocalLlamaServer(server_bin, port=LOCAL_LLM_PORT)
                llm_cfg["base_url"] = local_server.start(model_path)
                llm_cfg["api_key"] = "local"

            try:
                if len(self.project_dirs) > 1:
                    self.log.emit(
                        f"[StoryEngine] Génération du squelette multi-rushs ({len(self.project_dirs)} vidéos)..."
                    )
                    skeleton = build_multi_project_story_skeleton(
                        self.project_dirs,
                        self.config,
                        output_project_dir=self.project_dir,
                        story_arc=self.story_arc,
                        priority_keywords=self.priority_keywords,
                        include_broll=self.include_broll,
                        progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                    )
                else:
                    self.log.emit("[StoryEngine] Génération du squelette de pré-montage...")
                    skeleton = build_story_skeleton(
                        self.project_dir,
                        self.config,
                        story_arc=self.story_arc,
                        priority_keywords=self.priority_keywords,
                        include_broll=self.include_broll,
                        progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                    )
            finally:
                if local_server is not None:
                    local_server.stop()
            self.progress.emit(100, "terminé")
            self.log.emit(
                f"[StoryEngine] Squelette prêt ({skeleton.get('plan_count', 0)} plans, "
                f"mode={skeleton.get('mode', '')})."
            )
            self.finished_ok.emit(skeleton)
        except Exception as exc:
            self.failed.emit(str(exc))


class ExportWorker(QThread):
    """Worker asynchrone : génération des exports (JSON, MD, EDL, XML, SRT, VTT, Jump Cut)."""

    log = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        project_dir: str,
        config: dict[str, Any],
        formats: tuple[str, ...],
        *,
        jump_cut_min_silence_sec: float | None = None,
        jump_cut_noise_db: float | None = None,
    ) -> None:
        super().__init__()
        self.project_dir = project_dir
        self.config = copy.deepcopy(config)
        self.formats = formats
        self.jump_cut_min_silence_sec = jump_cut_min_silence_sec
        self.jump_cut_noise_db = jump_cut_noise_db

    def run(self) -> None:
        try:
            self.log.emit(f"[Export] Génération des formats : {', '.join(self.formats)}...")
            exported = export_all(
                self.project_dir,
                self.config,
                formats=self.formats,
                jump_cut_min_silence_sec=self.jump_cut_min_silence_sec,
                jump_cut_noise_db=self.jump_cut_noise_db,
            )
            verified: dict[str, str] = {}
            for fmt, path in exported.items():
                p = Path(path)
                if not p.is_file() or p.stat().st_size == 0:
                    raise RuntimeError(
                        f"Export {fmt.upper()} introuvable ou vide après génération : {p}"
                    )
                verified[fmt] = str(p.resolve())
            self.finished_ok.emit(verified)
        except Exception as exc:
            self.failed.emit(str(exc))


class HardwareScanWorker(QThread):
    """Worker asynchrone : scan des composants CPU/RAM/GPU/CUDA."""

    finished_ok = Signal(dict)

    def run(self) -> None:
        info = scan_hardware(_get_cuda_search_dirs())
        self.finished_ok.emit(info)


class CudaInstallWorker(QThread):
    """Worker asynchrone : télécharge et installe CUDA 12 dans USER_CUDA_DIR."""

    progress = Signal(int, str)
    finished_ok = Signal(int)
    failed = Signal(str)

    def run(self) -> None:
        try:
            dlls = install_cuda_runtime_dlls(
                USER_CUDA_DIR,
                progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished_ok.emit(len(dlls))
        except Exception as exc:
            self.failed.emit(str(exc))


class DriverInstallWorker(QThread):
    """Worker asynchrone : tente l'installation du pilote/CUDA NVIDIA via winget."""

    finished_ok = Signal(str)
    failed = Signal(str)

    def run(self) -> None:
        try:
            proc = subprocess.run(
                [
                    "winget",
                    "install",
                    "--id",
                    "Nvidia.CUDA",
                    "-e",
                    "--accept-source-agreements",
                    "--accept-package-agreements",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                self.finished_ok.emit("Installation NVIDIA via winget terminée.")
            else:
                self.failed.emit(proc.stderr.strip() or proc.stdout.strip() or "Échec winget.")
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateCheckWorker(QThread):
    """Worker asynchrone : vérifie la dernière release sur GitHub."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, current_version: str, repo: str = GITHUB_REPO) -> None:
        super().__init__()
        self.current_version = current_version
        self.repo = repo

    def run(self) -> None:
        try:
            info = check_latest_release(self.current_version, repo=self.repo)
            self.finished_ok.emit(info)
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateDownloadWorker(QThread):
    """Worker asynchrone : télécharge l'installateur de mise à jour depuis GitHub."""

    progress = Signal(int, int)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, url: str, filename: str) -> None:
        super().__init__()
        self.url = url
        self.filename = filename
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            path = download_update_installer(
                self.url,
                self.filename,
                progress_callback=lambda done, total: self.progress.emit(done, total),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(str(path))
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Fenêtre principale de DeRushLab (Studio Sombre NLE, 4 vues)."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        super().__init__()
        self.config_path = config_path
        self.config = load_config(config_path)
        raw_ffmpeg = str(self.config.get("app", {}).get("ffmpeg_path", "")).strip()
        if raw_ffmpeg and not Path(raw_ffmpeg).is_absolute():
            self.config.setdefault("app", {})["ffmpeg_path"] = str((APP_DIR / raw_ffmpeg).resolve())
        self.current_project_dir: Path | None = None
        self.batch_project_dirs: list[Path] = []
        self.current_state: dict[str, Any] = {}
        self.current_transcript_segments: list[dict[str, Any]] = []
        self.current_skeleton: dict[str, Any] = {}
        self._active_worker: QThread | None = None
        self._task_started_at: float | None = None
        self._accumulated_elapsed_sec: float = 0.0
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)
        self._models_worker: ModelsFetchWorker | None = None
        self._local_dl_worker: LocalModelDownloadWorker | None = None
        self._models_debounce_timer = QTimer(self)
        self._models_debounce_timer.setSingleShot(True)
        self._models_debounce_timer.setInterval(650)
        self._models_debounce_timer.timeout.connect(self._fetch_llm_models)
        self._search_debounce_timer = QTimer(self)
        self._search_debounce_timer.setSingleShot(True)
        self._search_debounce_timer.setInterval(150)
        self._search_debounce_timer.timeout.connect(self._filter_transcript_table)
        self._tray_icon: QSystemTrayIcon | None = None
        self._hw_info: dict[str, Any] = {}
        self._hw_prompted: bool = False
        self._hw_worker: QThread | None = None

        version = self.config.get("app", {}).get("version", "0.2.0")
        app_name = str(self.config.get("app", {}).get("name", "DeRushLab"))
        self.setWindowTitle(f"{app_name} — v{version}")
        icon_path = self._resolve_asset_path("assets/derushlab.png")
        if icon_path.is_file():
            qicon = QIcon(str(icon_path))
            self.setWindowIcon(qicon)
            if QSystemTrayIcon.isSystemTrayAvailable():
                self._tray_icon = QSystemTrayIcon(qicon, self)
                self._tray_icon.show()

        self.resize(1260, 830)
        self.setAcceptDrops(True)
        self._user_prefs = load_user_prefs()
        self.setStyleSheet(STUDIO_NLE_QSS)

        self._build_ui(version)
        valid_themes = {k for k, _ in UI_THEMES}
        saved_theme = str(self._user_prefs.get("ui_theme") or "studio_nle")
        self._ui_theme = saved_theme if saved_theme in valid_themes else "studio_nle"
        saved_font_key = str(self._user_prefs.get("font_size") or "normal")
        self._apply_font_size(saved_font_key, persist=False)
        self._refresh_projects_combo()
        self._load_story_arc_presets()
        QTimer.singleShot(250, self._start_hw_scan)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Traitement en cours",
                "Un traitement est en cours. Voulez-vous vraiment fermer DeRushLab ?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            if isinstance(self._active_worker, DerushWorker) and self._active_worker.is_paused():
                self._active_worker.set_paused(False)
            self._active_worker.terminate()
            self._active_worker.wait(2000)
        if self._hw_worker is not None and self._hw_worker.isRunning():
            self._hw_worker.wait(1500)
        if self._tray_icon is not None:
            self._tray_icon.hide()
        event.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        local_paths = [u.toLocalFile() for u in event.mimeData().urls() if u.toLocalFile()]
        if not local_paths:
            return
        self._switch_page(0)
        if len(local_paths) == 1 and self.list_queue.count() == 0:
            self.radio_local.setChecked(True)
            self.edit_source.setText(local_paths[0])
            self._update_time_estimate()
        else:
            for p in local_paths:
                self._add_to_queue(p)

    def _make_card(self) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        return card, layout

    def _build_ui(self, version: str) -> None:
        central = QWidget(self)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # Barre latérale gauche
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(250)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(14, 18, 14, 16)
        sb_layout.setSpacing(12)

        brand = QLabel("DeRushLab")
        brand.setObjectName("BrandTitle")
        sub = QLabel(f"Studio NLE • v{version}")
        sub.setObjectName("BrandSub")
        sb_layout.addWidget(brand)
        sb_layout.addWidget(sub)

        # Projet actif
        proj_card, proj_layout = self._make_card()
        proj_lbl = QLabel("Projet actif")
        proj_lbl.setObjectName("SectionTitle")
        proj_layout.addWidget(proj_lbl)
        self.projects_combo = QComboBox()
        proj_layout.addWidget(self.projects_combo)
        proj_btns = QHBoxLayout()
        self.btn_load_project = QPushButton("Ouvrir")
        self.btn_load_project.clicked.connect(self._on_open_selected_project)
        self.btn_refresh_projects = QPushButton("Rafraîchir")
        self.btn_refresh_projects.clicked.connect(self._refresh_projects_combo)
        proj_btns.addWidget(self.btn_load_project)
        proj_btns.addWidget(self.btn_refresh_projects)
        proj_layout.addLayout(proj_btns)
        self.lbl_active_project = QLabel("Aucun projet chargé")
        self.lbl_active_project.setWordWrap(True)
        self.lbl_active_project.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        proj_layout.addWidget(self.lbl_active_project)
        sb_layout.addWidget(proj_card)

        # Navigation verticale (4 vues)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: list[QPushButton] = []
        for idx, label in enumerate(
            (
                "1. Source & File",
                "2. Transcription",
                "3. Fil Rouge",
                "4. Montage & Exports",
            )
        ):
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c=False, i=idx: self._switch_page(i))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            sb_layout.addWidget(btn)
        self.nav_buttons[0].setChecked(True)

        sb_layout.addStretch(1)

        # Statut pipeline
        status_card, status_layout = self._make_card()
        st_title = QLabel("État du pipeline")
        st_title.setObjectName("SectionTitle")
        status_layout.addWidget(st_title)
        self.lbl_status_ingest = QLabel("● Ingestion : En attente")
        self.lbl_status_audio = QLabel("● Audio : En attente")
        self.lbl_status_trans = QLabel("● Transcription : En attente")
        self.lbl_status_story = QLabel("● Squelette : En attente")
        for lbl in (
            self.lbl_status_ingest,
            self.lbl_status_audio,
            self.lbl_status_trans,
            self.lbl_status_story,
        ):
            lbl.setStyleSheet("color: #9CA3AF; font-size: 12px;")
            status_layout.addWidget(lbl)
        sb_layout.addWidget(status_card)

        font_row = QHBoxLayout()
        font_row.setSpacing(6)
        lbl_font = QLabel("Police :")
        lbl_font.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        self.combo_font_size = QComboBox()
        for key, label, _px in FONT_SIZE_PRESETS:
            self.combo_font_size.addItem(label, key)
        self.combo_font_size.setCurrentIndex(1)
        self.combo_font_size.currentIndexChanged.connect(self._on_font_size_changed)
        font_row.addWidget(lbl_font)
        font_row.addWidget(self.combo_font_size, stretch=1)
        sb_layout.addLayout(font_row)

        self.btn_hw_diag = QPushButton("Diagnostic PC / GPU")
        self.btn_hw_diag.clicked.connect(self._on_open_hw_dialog)
        sb_layout.addWidget(self.btn_hw_diag)

        self.btn_credits = QPushButton("Crédits")
        self.btn_credits.clicked.connect(self._on_show_credits)
        sb_layout.addWidget(self.btn_credits)
        shell.addWidget(sidebar)

        # Zone centrale (4 pages)
        self.pages = QStackedWidget()
        self.tabs = self.pages
        self.pages.addWidget(self._build_page_source())
        self.pages.addWidget(self._build_page_transcript())
        self.pages.addWidget(self._build_page_story())
        self.pages.addWidget(self._build_page_exports())
        shell.addWidget(self.pages, stretch=1)

        self.setCentralWidget(central)

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)

    def _build_page_source(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)

        src_card, src_layout = self._make_card()
        title = QLabel("1. Importer une ou plusieurs vidéos (glisser-déposer supporté)")
        title.setObjectName("SectionTitle")
        src_layout.addWidget(title)

        src_form = QFormLayout()
        src_form.setSpacing(8)

        mode_row = QHBoxLayout()
        self.radio_local = QRadioButton("Fichier local")
        self.radio_local.setChecked(True)
        self.radio_url = QRadioButton("Lien URL (yt-dlp)")
        mode_row.addWidget(self.radio_local)
        mode_row.addWidget(self.radio_url)
        mode_row.addStretch(1)
        src_form.addRow("Type :", mode_row)

        input_row = QHBoxLayout()
        self.edit_source = QLineEdit()
        self.edit_source.setPlaceholderText("Glissez une ou plusieurs vidéos ici, Parcourir, ou collez une URL...")
        self.edit_source.editingFinished.connect(self._update_time_estimate)
        self.btn_browse = QPushButton("Parcourir...")
        self.btn_browse.clicked.connect(self._on_browse_video)
        self.btn_add_queue = QPushButton("+ File")
        self.btn_add_queue.clicked.connect(self._on_add_current_to_queue)
        input_row.addWidget(self.edit_source, stretch=1)
        input_row.addWidget(self.btn_browse)
        input_row.addWidget(self.btn_add_queue)
        src_form.addRow("Média :", input_row)

        self.edit_project_name = QLineEdit()
        self.edit_project_name.setPlaceholderText("Optionnel (nom automatique sinon)")
        src_form.addRow("Nom projet :", self.edit_project_name)

        opts_row = QHBoxLayout()
        self.combo_language = QComboBox()
        self.combo_language.addItems(["fr", "en", "es", "de", "auto"])
        default_lang = str(self.config.get("transcription", {}).get("language", "fr"))
        if default_lang in ("fr", "en", "es", "de", "auto"):
            self.combo_language.setCurrentText(default_lang)

        self.combo_whisper_model = QComboBox()
        for model_id, model_label in WHISPER_MODELS:
            self.combo_whisper_model.addItem(model_label, model_id)
        default_model = str(self.config.get("transcription", {}).get("model_size", "medium"))
        idx_model = self.combo_whisper_model.findData(default_model)
        if idx_model >= 0:
            self.combo_whisper_model.setCurrentIndex(idx_model)
        self.combo_whisper_model.currentIndexChanged.connect(self._update_time_estimate)

        opts_row.addWidget(QLabel("Langue :"))
        opts_row.addWidget(self.combo_language)
        opts_row.addSpacing(14)
        opts_row.addWidget(QLabel("Modèle Whisper :"))
        opts_row.addWidget(self.combo_whisper_model, stretch=1)
        src_form.addRow("Options :", opts_row)
        src_layout.addLayout(src_form)

        # Options avancées avant dérush : Diarisation, Trim Silences (NON coché par défaut), Notification
        adv_row = QHBoxLayout()
        self.chk_diarization = QCheckBox("Identifier les intervenants (Diarisation)")
        self.chk_diarization.setChecked(
            bool(self.config.get("transcription", {}).get("diarization_enabled", False))
        )
        self.chk_visual_analysis = QCheckBox("Analyser aussi la vidéo (plans / B-roll)")
        self.chk_visual_analysis.setChecked(False)
        self.chk_notify_sound = QCheckBox("Notification fin de traitement")
        self.chk_notify_sound.setChecked(True)
        adv_row.addWidget(self.chk_diarization)
        adv_row.addSpacing(10)
        adv_row.addWidget(self.chk_visual_analysis)
        adv_row.addSpacing(10)
        adv_row.addWidget(self.chk_notify_sound)
        adv_row.addStretch(1)
        src_layout.addLayout(adv_row)

        silence_row = QHBoxLayout()
        self.chk_silence_trim = QCheckBox("Détection / trim des silences (Jump Cut)")
        self.chk_silence_trim.setChecked(False)  # Non sélectionné par défaut
        self.chk_silence_trim.toggled.connect(self._on_toggle_silence_inputs)

        self.spin_silence_min = QDoubleSpinBox()
        self.spin_silence_min.setRange(0.3, 15.0)
        self.spin_silence_min.setSingleStep(0.1)
        self.spin_silence_min.setValue(
            float(self.config.get("audio", {}).get("silence_min_duration_sec", 1.5))
        )
        self.spin_silence_min.setEnabled(False)

        self.spin_silence_db = QDoubleSpinBox()
        self.spin_silence_db.setRange(-60.0, -15.0)
        self.spin_silence_db.setSingleStep(1.0)
        self.spin_silence_db.setValue(
            float(self.config.get("audio", {}).get("silence_noise_db", -35.0))
        )
        self.spin_silence_db.setEnabled(False)

        silence_row.addWidget(self.chk_silence_trim)
        silence_row.addSpacing(12)
        silence_row.addWidget(QLabel("Silence min (s) :"))
        silence_row.addWidget(self.spin_silence_min)
        silence_row.addSpacing(8)
        silence_row.addWidget(QLabel("Seuil (dB) :"))
        silence_row.addWidget(self.spin_silence_db)
        silence_row.addStretch(1)
        src_layout.addLayout(silence_row)

        # File d'attente multi-vidéos (Batch)
        queue_header = QHBoxLayout()
        queue_header.addWidget(QLabel("File d'attente multi-vidéos (optionnel) :"))
        self.btn_add_multi = QPushButton("+ Ajouter plusieurs vidéos...")
        self.btn_add_multi.clicked.connect(self._on_browse_multi_videos)
        self.btn_remove_queue = QPushButton("Retirer")
        self.btn_remove_queue.clicked.connect(self._on_remove_queue_item)
        self.btn_clear_queue = QPushButton("Vider")
        self.btn_clear_queue.clicked.connect(lambda: self.list_queue.clear())
        queue_header.addStretch(1)
        queue_header.addWidget(self.btn_add_multi)
        queue_header.addWidget(self.btn_remove_queue)
        queue_header.addWidget(self.btn_clear_queue)
        src_layout.addLayout(queue_header)

        self.list_queue = QListWidget()
        self.list_queue.setMaximumHeight(68)
        src_layout.addWidget(self.list_queue)

        hw_row = QHBoxLayout()
        self.lbl_hw_banner = QLabel("Analyse des composants du PC en cours...")
        self.lbl_hw_banner.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        self.lbl_hw_banner.setWordWrap(True)
        self.btn_hw_optimize = QPushButton("Optimiser / Installer GPU")
        self.btn_hw_optimize.setVisible(False)
        self.btn_hw_optimize.clicked.connect(self._on_open_hw_dialog)
        hw_row.addWidget(self.lbl_hw_banner, stretch=1)
        hw_row.addWidget(self.btn_hw_optimize)
        src_layout.addLayout(hw_row)

        self.lbl_time_estimate = QLabel(
            "⏱ Sélectionnez une vidéo et un modèle pour voir l'estimation de durée."
        )
        self.lbl_time_estimate.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: 500;")
        self.lbl_time_estimate.setWordWrap(True)
        src_layout.addWidget(self.lbl_time_estimate)

        action_row = QHBoxLayout()
        self.btn_run_derush = QPushButton("Lancer le dérushage & transcription")
        self.btn_run_derush.setObjectName("PrimaryButton")
        self.btn_run_derush.clicked.connect(self._on_start_derush)
        self.btn_pause_derush = QPushButton("Pause")
        self.btn_pause_derush.setObjectName("PauseButton")
        self.btn_pause_derush.setIcon(_make_pause_icon())
        self.btn_pause_derush.setEnabled(False)
        self.btn_pause_derush.clicked.connect(self._on_toggle_pause_derush)
        action_row.addWidget(self.btn_run_derush, stretch=1)
        action_row.addWidget(self.btn_pause_derush)
        src_layout.addLayout(action_row)
        layout.addWidget(src_card)

        # Carte 2 : Suivi en direct
        live_card, live_layout = self._make_card()
        live_header = QHBoxLayout()
        self.lbl_current_action = QLabel("Prêt à démarrer.")
        self.lbl_current_action.setStyleSheet("font-weight: 600; color: #F3F4F6;")
        self.lbl_remaining = QLabel("Temps restant : --")
        self.lbl_remaining.setStyleSheet("color: #34D399; font-weight: 600;")
        self.lbl_elapsed = QLabel("Temps écoulé : 00:00")
        self.lbl_elapsed.setStyleSheet("color: #60A5FA; font-weight: 600;")
        live_header.addWidget(self.lbl_current_action, stretch=1)
        live_header.addWidget(self.lbl_remaining)
        live_header.addSpacing(14)
        live_header.addWidget(self.lbl_elapsed)
        live_layout.addLayout(live_header)

        self.progress_derush = QProgressBar()
        self.progress_derush.setRange(0, 100)
        live_layout.addWidget(self.progress_derush)

        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        self.txt_logs.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        live_layout.addWidget(self.txt_logs, stretch=1)
        layout.addWidget(live_card, stretch=1)

        return page

    def _build_page_transcript(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        card, card_layout = self._make_card()
        title = QLabel("2. Recherche plein texte & Sous-titres")
        title.setObjectName("SectionTitle")
        card_layout.addWidget(title)

        filter_row = QHBoxLayout()
        self.edit_search_transcript = QLineEdit()
        self.edit_search_transcript.setPlaceholderText("Rechercher un mot, une phrase, un sujet dans le rush...")
        self.edit_search_transcript.textChanged.connect(lambda: self._search_debounce_timer.start())

        self.combo_speaker_filter = QComboBox()
        self.combo_speaker_filter.addItem("Tous les intervenants", "ALL")
        self.combo_speaker_filter.currentIndexChanged.connect(self._filter_transcript_table)

        self.lbl_search_count = QLabel("0 segments")
        self.lbl_search_count.setStyleSheet("color: #9CA3AF; font-size: 12px;")

        filter_row.addWidget(self.edit_search_transcript, stretch=1)
        filter_row.addWidget(self.combo_speaker_filter)
        filter_row.addWidget(self.lbl_search_count)
        card_layout.addLayout(filter_row)

        self.table_transcript = QTableWidget(0, 5)
        self.table_transcript.setAlternatingRowColors(True)
        self.table_transcript.setHorizontalHeaderLabels(["#", "Intervenant", "Début", "Fin", "Texte"])
        self.table_transcript.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_transcript.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        card_layout.addWidget(self.table_transcript, stretch=1)

        bottom_row = QHBoxLayout()
        self.btn_preview_segment = QPushButton("Aperçu vidéo au segment sélectionné")
        self.btn_preview_segment.setIcon(_make_play_icon("#F3F4F6"))
        self.btn_preview_segment.clicked.connect(self._on_preview_transcript_segment)
        self.btn_export_srt = QPushButton("Exporter SRT")
        self.btn_export_srt.clicked.connect(lambda: self._on_export(("srt",)))
        self.btn_export_vtt = QPushButton("Exporter VTT")
        self.btn_export_vtt.clicked.connect(lambda: self._on_export(("vtt",)))
        bottom_row.addWidget(self.btn_preview_segment)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.btn_export_srt)
        bottom_row.addWidget(self.btn_export_vtt)
        card_layout.addLayout(bottom_row)

        layout.addWidget(card, stretch=1)
        return page

    def _build_page_story(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        card, card_layout = self._make_card()
        title = QLabel("3. Structure narrative (Fil Rouge & Mots-clés)")
        title.setObjectName("SectionTitle")
        card_layout.addWidget(title)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Modèle :"))
        self.combo_arc_preset = QComboBox()
        preset_row.addWidget(self.combo_arc_preset, stretch=1)
        self.btn_load_preset = QPushButton("Charger le modèle")
        self.btn_load_preset.clicked.connect(self._on_apply_preset)
        preset_row.addWidget(self.btn_load_preset)
        card_layout.addLayout(preset_row)

        meta_row = QHBoxLayout()
        self.edit_story_title = QLineEdit("Mon Projet Vidéo")
        self.spin_target_minutes = QDoubleSpinBox()
        self.spin_target_minutes.setRange(0.5, 240.0)
        self.spin_target_minutes.setSingleStep(0.5)
        self.spin_target_minutes.setValue(
            round(float(self.config.get("story_engine", {}).get("target_duration_sec", 180)) / 60.0, 2)
        )
        meta_row.addWidget(QLabel("Titre :"))
        meta_row.addWidget(self.edit_story_title, stretch=1)
        meta_row.addSpacing(12)
        meta_row.addWidget(QLabel("Durée cible (min) :"))
        meta_row.addWidget(self.spin_target_minutes)
        card_layout.addLayout(meta_row)

        kw_row = QHBoxLayout()
        kw_row.addWidget(QLabel("Mots-clés prioritaires :"))
        self.edit_priority_keywords = QLineEdit()
        self.edit_priority_keywords.setPlaceholderText(
            "Ex: secret, résultat, problème, conclusion (séparés par des virgules)"
        )
        kw_row.addWidget(self.edit_priority_keywords, stretch=1)
        card_layout.addLayout(kw_row)

        # Barre IA narrative compacte sur 2 lignes (lisibilité max pour Modèle et Clé API)
        llm_row_1 = QHBoxLayout()
        llm_row_1.setSpacing(8)
        llm_row_1.addWidget(QLabel("IA narrative :"))
        self.combo_llm_provider = QComboBox()
        for key in ("gemini", "groq", "openai", "local"):
            preset = LLM_PROVIDERS[key]
            self.combo_llm_provider.addItem(str(preset["label"]), key)
        llm_row_1.addWidget(self.combo_llm_provider)

        llm_row_1.addSpacing(8)
        llm_row_1.addWidget(QLabel("Modèle :"))
        self.combo_llm_model = QComboBox()
        self.combo_llm_model.setEditable(True)
        self.combo_llm_model.setMinimumWidth(290)
        self.combo_llm_model.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.combo_llm_model.view().setMinimumWidth(360)
        llm_row_1.addWidget(self.combo_llm_model, stretch=1)

        self.btn_llm_refresh_models = QPushButton("Rafraîchir")
        self.btn_llm_refresh_models.setToolTip("Charger les modèles accessibles avec cette clé API")
        self.btn_llm_refresh_models.clicked.connect(self._fetch_llm_models)
        llm_row_1.addWidget(self.btn_llm_refresh_models)
        card_layout.addLayout(llm_row_1)

        llm_row_2 = QHBoxLayout()
        llm_row_2.setSpacing(8)
        llm_row_2.addWidget(QLabel("Clé API :"))
        self.edit_llm_api_key = QLineEdit()
        self.edit_llm_api_key.setEchoMode(QLineEdit.Password)
        self.edit_llm_api_key.setPlaceholderText("Clé API (sauvegardée localement sur ce PC)")
        llm_row_2.addWidget(self.edit_llm_api_key, stretch=1)

        self.btn_llm_get_key = QPushButton("Clé gratuite")
        self.btn_llm_get_key.clicked.connect(self._on_open_llm_key_url)
        llm_row_2.addWidget(self.btn_llm_get_key)
        card_layout.addLayout(llm_row_2)

        self.lbl_llm_status = QLabel("● Sans clé — mode secours basique")
        self.lbl_llm_status.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 500;")
        card_layout.addWidget(self.lbl_llm_status)

        self._init_llm_controls()

        self.table_steps = QTableWidget(0, 5)
        self.table_steps.setAlternatingRowColors(True)
        self.table_steps.setHorizontalHeaderLabels(
            ["Ordre", "Nom étape", "Objectif narratif", "Critères sélection", "Durée (min)"]
        )
        self.table_steps.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        card_layout.addWidget(self.table_steps, stretch=1)

        btn_steps_row = QHBoxLayout()
        self.btn_add_step = QPushButton("+ Ajouter étape")
        self.btn_add_step.clicked.connect(self._on_add_story_step)
        self.btn_del_step = QPushButton("- Supprimer étape")
        self.btn_del_step.clicked.connect(self._on_remove_story_step)
        self.chk_include_broll = QCheckBox("Inclure les plans visuels muets (B-roll)")
        self.chk_include_broll.setChecked(True)
        self.chk_force_deterministic = QCheckBox("Mode hors-ligne (sans clé API LLM)")
        self.chk_force_deterministic.toggled.connect(lambda _c: self._update_llm_status_label())
        btn_steps_row.addWidget(self.btn_add_step)
        btn_steps_row.addWidget(self.btn_del_step)
        btn_steps_row.addStretch(1)
        btn_steps_row.addWidget(self.chk_include_broll)
        btn_steps_row.addSpacing(10)
        btn_steps_row.addWidget(self.chk_force_deterministic)
        card_layout.addLayout(btn_steps_row)

        self.progress_story = QProgressBar()
        self.progress_story.setRange(0, 100)
        self.progress_story.setValue(0)
        self.progress_story.setFormat("Squelette : %p%")
        self.progress_story.setVisible(False)
        card_layout.addWidget(self.progress_story)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.btn_clean_derush = QPushButton("Dérush Propre (silences + répétitions)")
        self.btn_clean_derush.setObjectName("PrimaryButton")
        self.btn_clean_derush.setToolTip(
            "Mode universel recommandé (face-cam, interview, tuto) : retire silences, hésitations et faux départs."
        )
        self.btn_clean_derush.clicked.connect(self._on_run_clean_derush)
        action_row.addWidget(self.btn_clean_derush, stretch=1)

        self.btn_generate_skeleton = QPushButton("Générer par Fil Rouge (avancé)")
        self.btn_generate_skeleton.clicked.connect(self._on_generate_skeleton)
        action_row.addWidget(self.btn_generate_skeleton, stretch=1)
        card_layout.addLayout(action_row)

        layout.addWidget(card, stretch=1)
        return page

    def _build_page_exports(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)

        alert_card, alert_layout = self._make_card()
        alert_lbl = QLabel("Alertes narratives")
        alert_lbl.setObjectName("SectionTitle")
        alert_layout.addWidget(alert_lbl)
        self.list_alerts = QListWidget()
        self.list_alerts.setMaximumHeight(72)
        alert_layout.addWidget(self.list_alerts)
        layout.addWidget(alert_card)

        plans_card, plans_layout = self._make_card()
        plans_lbl = QLabel("4. Squelette, Jump Cut & Exports")
        plans_lbl.setObjectName("SectionTitle")
        plans_layout.addWidget(plans_lbl)

        self.table_plans = QTableWidget(0, 9)
        self.table_plans.setAlternatingRowColors(True)
        self.table_plans.setHorizontalHeaderLabels(
            ["Actif", "#", "Étape", "Start TC", "End TC", "Durée (s)", "Score", "Résumé", "Note de montage"]
        )
        self.table_plans.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_plans.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
        self.table_plans.horizontalHeader().setSectionResizeMode(8, QHeaderView.Stretch)
        plans_layout.addWidget(self.table_plans, stretch=1)

        plan_actions = QHBoxLayout()
        self.btn_plan_up = QPushButton("↑ Monter")
        self.btn_plan_up.clicked.connect(lambda: self._move_selected_plan(-1))
        self.btn_plan_down = QPushButton("↓ Descendre")
        self.btn_plan_down.clicked.connect(lambda: self._move_selected_plan(1))
        self.btn_save_plans = QPushButton("Enregistrer modifications")
        self.btn_save_plans.clicked.connect(self._on_save_plan_edits)
        self.btn_preview = QPushButton("Aperçu au timecode")
        self.btn_preview.setIcon(_make_play_icon("#F3F4F6"))
        self.btn_preview.clicked.connect(self._on_preview_plan)

        plan_actions.addWidget(self.btn_plan_up)
        plan_actions.addWidget(self.btn_plan_down)
        plan_actions.addWidget(self.btn_save_plans)
        plan_actions.addStretch(1)
        plan_actions.addWidget(self.btn_preview)
        plans_layout.addLayout(plan_actions)

        # Panneau Jump Cut (réglable avant export)
        jc_row = QHBoxLayout()
        jc_row.addWidget(QLabel("Jump Cut (nettoyage temps morts) — Silence min (s) :"))
        self.spin_export_silence_min = QDoubleSpinBox()
        self.spin_export_silence_min.setRange(0.3, 15.0)
        self.spin_export_silence_min.setSingleStep(0.1)
        self.spin_export_silence_min.setValue(
            float(self.config.get("audio", {}).get("silence_min_duration_sec", 1.5))
        )
        jc_row.addWidget(self.spin_export_silence_min)

        jc_row.addWidget(QLabel("Seuil (dB) :"))
        self.spin_export_noise_db = QDoubleSpinBox()
        self.spin_export_noise_db.setRange(-60.0, -15.0)
        self.spin_export_noise_db.setSingleStep(1.0)
        self.spin_export_noise_db.setValue(
            float(self.config.get("audio", {}).get("silence_noise_db", -35.0))
        )
        jc_row.addWidget(self.spin_export_noise_db)

        btn_jc_edl = QPushButton("EDL Jump Cut")
        btn_jc_edl.clicked.connect(lambda: self._on_export(("jumpcut_edl",)))
        btn_jc_xml = QPushButton("XML Jump Cut")
        btn_jc_xml.clicked.connect(lambda: self._on_export(("jumpcut_xml",)))
        jc_row.addWidget(btn_jc_edl)
        jc_row.addWidget(btn_jc_xml)
        jc_row.addStretch(1)
        plans_layout.addLayout(jc_row)

        # Chapitres YouTube
        yt_row = QHBoxLayout()
        self.txt_youtube_preview = QPlainTextEdit()
        self.txt_youtube_preview.setReadOnly(True)
        self.txt_youtube_preview.setMaximumHeight(82)
        self.txt_youtube_preview.setPlaceholderText("Résumé & chapitres YouTube générés automatiquement...")
        yt_btns = QVBoxLayout()
        btn_yt_copy = QPushButton("Copier chapitres YouTube")
        btn_yt_copy.clicked.connect(self._on_copy_youtube)
        btn_yt_export = QPushButton("Exporter .txt YouTube")
        btn_yt_export.clicked.connect(lambda: self._on_export(("youtube",)))
        yt_btns.addWidget(btn_yt_copy)
        yt_btns.addWidget(btn_yt_export)
        yt_row.addWidget(self.txt_youtube_preview, stretch=1)
        yt_row.addLayout(yt_btns)
        plans_layout.addLayout(yt_row)

        export_row = QHBoxLayout()
        for fmt_label, fmt_key, is_primary in (
            ("JSON", ("json",), False),
            ("Markdown", ("md",), False),
            ("EDL", ("edl",), False),
            ("XML", ("xml",), False),
            ("SRT", ("srt",), False),
            ("VTT", ("vtt",), False),
            ("Tout exporter", ("json", "md", "edl", "xml", "srt", "vtt", "youtube"), True),
        ):
            btn = QPushButton(fmt_label)
            if is_primary:
                btn.setObjectName("PrimaryButton")
            btn.clicked.connect(lambda _checked=False, f=fmt_key: self._on_export(f))
            export_row.addWidget(btn)
        btn_open_exports = QPushButton("Ouvrir dossier")
        btn_open_exports.clicked.connect(self._on_open_exports_dir)
        export_row.addWidget(btn_open_exports)
        plans_layout.addLayout(export_row)

        self.lbl_export_result = QLabel("Aucun export généré.")
        self.lbl_export_result.setWordWrap(True)
        self.lbl_export_result.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        plans_layout.addWidget(self.lbl_export_result)

        layout.addWidget(plans_card, stretch=1)
        return page

    def _on_toggle_silence_inputs(self, checked: bool) -> None:
        self.spin_silence_min.setEnabled(checked)
        self.spin_silence_db.setEnabled(checked)

    def _set_badge(self, label: QLabel, name: str, status: str) -> None:
        colors = {"OK": "#10B981", "En cours": "#F59E0B", "En attente": "#9CA3AF"}
        color = colors.get(status, "#9CA3AF")
        label.setText(f"● {name} : {status}")
        label.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 500;")

    def _append_log(self, msg: str) -> None:
        self.txt_logs.appendPlainText(msg)
        sb = self.txt_logs.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _start_elapsed_timer(self) -> None:
        self._accumulated_elapsed_sec = 0.0
        self._task_started_at = time.monotonic()
        self.lbl_elapsed.setText("Temps écoulé : 00:00")
        self._elapsed_timer.start()

    def _pause_elapsed_timer(self) -> None:
        if self._task_started_at is not None:
            self._accumulated_elapsed_sec += time.monotonic() - self._task_started_at
            self._task_started_at = None
        self._elapsed_timer.stop()

    def _resume_elapsed_timer(self) -> None:
        self._task_started_at = time.monotonic()
        self._elapsed_timer.start()

    def _stop_elapsed_timer(self) -> None:
        self._elapsed_timer.stop()
        self._task_started_at = None
        self._accumulated_elapsed_sec = 0.0

    def _on_elapsed_tick(self) -> None:
        if self._task_started_at is not None:
            elapsed = self._accumulated_elapsed_sec + (time.monotonic() - self._task_started_at)
            self.lbl_elapsed.setText(f"Temps écoulé : {_format_mm_ss(elapsed)}")

    def _on_derush_progress(self, val: int, txt: str) -> None:
        self.progress_derush.setValue(val)
        self.progress_derush.setFormat(f"%p% - {txt}")
        self.lbl_current_action.setText(txt)

    def _get_projects_root(self) -> Path:
        raw = Path(self.config.get("app", {}).get("work_dir", "./projects"))
        return raw if raw.is_absolute() else (APP_DIR / raw)

    def _refresh_projects_combo(self) -> None:
        self.projects_combo.clear()
        root = self._get_projects_root()
        if not root.is_dir():
            return
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and (entry / "project_state.json").is_file():
                self.projects_combo.addItem(entry.name, str(entry))

    def _on_open_selected_project(self) -> None:
        data = self.projects_combo.currentData()
        if not data:
            return
        self._load_project(Path(data))

    def _load_project(self, project_dir: Path) -> None:
        self.current_project_dir = project_dir
        self.current_state = load_project_state(project_dir)
        self.lbl_active_project.setText(f"Dossier : {project_dir.name}")

        steps = self.current_state.get("steps", {})
        self._set_badge(self.lbl_status_ingest, "Ingestion", "OK" if steps.get("ingested") else "En attente")
        self._set_badge(self.lbl_status_audio, "Audio", "OK" if steps.get("audio_extracted") else "En attente")
        self._set_badge(self.lbl_status_trans, "Transcription", "OK" if steps.get("transcribed") else "En attente")
        self._set_badge(self.lbl_status_story, "Squelette", "OK" if steps.get("story_structured") else "En attente")

        # Charger transcript_index.json pour la vue Recherche
        index_path = project_dir / TRANSCRIPT_INDEX_FILENAME
        if index_path.is_file():
            with index_path.open("r", encoding="utf-8") as handle:
                t_data = json.load(handle)
            self.current_transcript_segments = t_data.get("segments") or []
        else:
            self.current_transcript_segments = []
        self._refresh_speaker_filter()
        self._filter_transcript_table()

        skeleton_path = project_dir / STORY_SKELETON_FILENAME
        if skeleton_path.is_file():
            with skeleton_path.open("r", encoding="utf-8") as handle:
                self.current_skeleton = json.load(handle)
            self._populate_skeleton_tab(self.current_skeleton)
        else:
            self.current_skeleton = {}
            self.table_plans.setRowCount(0)
            self.list_alerts.clear()
            self.txt_youtube_preview.clear()

    def _refresh_speaker_filter(self) -> None:
        current = self.combo_speaker_filter.currentData()
        self.combo_speaker_filter.blockSignals(True)
        self.combo_speaker_filter.clear()
        self.combo_speaker_filter.addItem("Tous les intervenants", "ALL")
        speakers = sorted(
            {str(s.get("speaker", "")).strip() for s in self.current_transcript_segments if s.get("speaker")}
        )
        for sp in speakers:
            self.combo_speaker_filter.addItem(sp, sp)
        idx = self.combo_speaker_filter.findData(current)
        if idx >= 0:
            self.combo_speaker_filter.setCurrentIndex(idx)
        self.combo_speaker_filter.blockSignals(False)

    def _filter_transcript_table(self) -> None:
        query = self.edit_search_transcript.text().strip().lower()
        speaker_filter = self.combo_speaker_filter.currentData() or "ALL"
        matches = []
        for seg in self.current_transcript_segments:
            sp = str(seg.get("speaker") or "Intervenant 1")
            if speaker_filter != "ALL" and sp != speaker_filter:
                continue
            txt = str(seg.get("text", ""))
            if query and query not in txt.lower():
                continue
            matches.append(seg)

        self.table_transcript.setUpdatesEnabled(False)
        try:
            self.table_transcript.setRowCount(len(matches))
            for row, seg in enumerate(matches):
                sp = str(seg.get("speaker") or "—")
                for col, val in (
                    (0, str(seg.get("segment_id", row + 1))),
                    (1, sp),
                    (2, str(seg.get("start_tc", ""))),
                    (3, str(seg.get("end_tc", ""))),
                    (4, str(seg.get("text", ""))),
                ):
                    item = QTableWidgetItem(val)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    if col == 0:
                        item.setData(Qt.UserRole, float(seg.get("start_sec", 0.0)))
                    self.table_transcript.setItem(row, col, item)
        finally:
            self.table_transcript.setUpdatesEnabled(True)
        self.lbl_search_count.setText(f"{len(matches)} / {len(self.current_transcript_segments)} segments")

    def _on_preview_transcript_segment(self) -> None:
        row = self.table_transcript.currentRow()
        if row < 0:
            QMessageBox.information(self, "Sélection requise", "Sélectionnez un segment dans le tableau.")
            return
        item = self.table_transcript.item(row, 0)
        start_sec = float(item.data(Qt.UserRole) or 0.0)
        self._launch_media_preview(start_sec)

    def _on_browse_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Sélectionner une vidéo",
            str(APP_DIR),
            "Vidéos (*.mp4 *.mkv *.mov *.avi *.webm *.mxf);;Tous (*.*)",
        )
        if file_path:
            self.radio_local.setChecked(True)
            self.edit_source.setText(file_path)
            self._update_time_estimate()

    def _on_browse_multi_videos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Ajouter plusieurs vidéos à la file d'attente",
            str(APP_DIR),
            "Vidéos (*.mp4 *.mkv *.mov *.avi *.webm *.mxf);;Tous (*.*)",
        )
        for f in files:
            self._add_to_queue(f)

    def _add_to_queue(self, source: str) -> None:
        cleaned = source.strip()
        if not cleaned:
            return
        existing = [self.list_queue.item(i).text() for i in range(self.list_queue.count())]
        if cleaned not in existing:
            self.list_queue.addItem(cleaned)

    def _on_add_current_to_queue(self) -> None:
        src = self.edit_source.text().strip()
        if src:
            self._add_to_queue(src)
            self.edit_source.clear()

    def _on_remove_queue_item(self) -> None:
        row = self.list_queue.currentRow()
        if row >= 0:
            self.list_queue.takeItem(row)

    def _update_time_estimate(self) -> None:
        source = self.edit_source.text().strip()
        model_id = str(self.combo_whisper_model.currentData() or "medium")
        if not source:
            self.lbl_time_estimate.setText(
                "⏱ Sélectionnez une vidéo et un modèle pour voir l'estimation de durée."
            )
            return
        if is_url(source):
            self.lbl_time_estimate.setText(
                f"⏱ Lien URL ({model_id}) : la durée exacte sera estimée après téléchargement."
            )
            return

        path = Path(source)
        if not path.is_file():
            self.lbl_time_estimate.setText("⏱ Fichier introuvable — vérifiez le chemin.")
            return

        duration_sec = 0.0
        try:
            _, ffprobe_bin = resolve_ffmpeg_binaries(self.config)
            meta = probe_media(path, ffprobe_bin)
            duration_sec = float(meta.get("duration_sec") or 0.0)
        except Exception:
            duration_sec = 0.0

        if duration_sec <= 0:
            self.lbl_time_estimate.setText(
                f"⏱ Vidéo prête ({path.name}) — durée exacte calculée au lancement."
            )
            return

        cpu_min_f, cpu_max_f, gpu_f = MODEL_SPEED_FACTORS.get(model_id, (0.7, 1.2, 0.08))
        prep_sec = max(5.0, duration_sec * 0.02)
        cpu_min = prep_sec + duration_sec * cpu_min_f
        cpu_max = prep_sec + duration_sec * cpu_max_f
        gpu_est = prep_sec + duration_sec * gpu_f
        self.lbl_time_estimate.setText(
            f"⏱ Vidéo : {_format_human_duration(duration_sec)} — Temps estimé ({model_id}) : "
            f"~{_format_human_duration(cpu_min)} à {_format_human_duration(cpu_max)} (CPU) "
            f"| ~{_format_human_duration(gpu_est)} (GPU CUDA)"
        )

    def _reset_pause_button(self) -> None:
        self.btn_pause_derush.setEnabled(False)
        self.btn_pause_derush.setText("Pause")
        self.btn_pause_derush.setIcon(_make_pause_icon())
        self.btn_pause_derush.setProperty("paused", "false")
        self.btn_pause_derush.style().unpolish(self.btn_pause_derush)
        self.btn_pause_derush.style().polish(self.btn_pause_derush)

    def _on_start_derush(self) -> None:
        sources = [self.list_queue.item(i).text().strip() for i in range(self.list_queue.count())]
        single = self.edit_source.text().strip()
        if single and single not in sources:
            sources.insert(0, single)
        sources = [s for s in sources if s]

        if not sources:
            QMessageBox.warning(
                self,
                "Source manquante",
                "Sélectionnez une vidéo, saisissez une URL ou remplissez la file d'attente.",
            )
            return

        cfg = copy.deepcopy(self.config)
        lang = self.combo_language.currentText()
        cfg.setdefault("transcription", {})["language"] = None if lang == "auto" else lang
        cfg["transcription"]["model_size"] = str(self.combo_whisper_model.currentData() or "medium")
        cfg["transcription"]["diarization_enabled"] = self.chk_diarization.isChecked()
        cfg.setdefault("audio", {})["detect_silences_enabled"] = self.chk_silence_trim.isChecked()
        cfg["audio"]["silence_min_duration_sec"] = self.spin_silence_min.value()
        cfg["audio"]["silence_noise_db"] = self.spin_silence_db.value()
        cfg.setdefault("app", {})["work_dir"] = str(self._get_projects_root())

        # Synchronise aussi les réglages Jump Cut vers l'onglet 4
        self.spin_export_silence_min.setValue(self.spin_silence_min.value())
        self.spin_export_noise_db.setValue(self.spin_silence_db.value())

        self.btn_run_derush.setEnabled(False)
        self.btn_pause_derush.setEnabled(True)
        self.btn_pause_derush.setText("Pause")
        self.btn_pause_derush.setIcon(_make_pause_icon())
        self.btn_pause_derush.setProperty("paused", "false")
        self.btn_pause_derush.style().unpolish(self.btn_pause_derush)
        self.btn_pause_derush.style().polish(self.btn_pause_derush)
        self.progress_derush.setValue(0)
        self.lbl_remaining.setText("Temps restant : calcul en cours...")
        self._start_elapsed_timer()

        worker = DerushWorker(
            sources,
            cfg,
            project_id=self.edit_project_name.text().strip() or None,
            detect_silences=self.chk_silence_trim.isChecked(),
            diarization=self.chk_diarization.isChecked(),
            analyze_visuals=self.chk_visual_analysis.isChecked(),
        )
        worker.progress.connect(self._on_derush_progress)
        worker.eta_updated.connect(self.lbl_remaining.setText)
        worker.step_status.connect(self._on_step_status)
        worker.log.connect(self._append_log)
        worker.project_completed.connect(self._on_single_project_completed)
        worker.finished_ok.connect(self._on_derush_finished)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_single_project_completed(self, state: dict[str, Any]) -> None:
        self._refresh_projects_combo()
        if state.get("project_dir"):
            self._load_project(Path(state["project_dir"]))

    def _on_toggle_pause_derush(self) -> None:
        if not isinstance(self._active_worker, DerushWorker) or not self._active_worker.isRunning():
            return
        if self._active_worker.is_paused():
            self._active_worker.set_paused(False)
            self._resume_elapsed_timer()
            self.btn_pause_derush.setText("Pause")
            self.btn_pause_derush.setIcon(_make_pause_icon())
            self.btn_pause_derush.setProperty("paused", "false")
            self.btn_pause_derush.style().unpolish(self.btn_pause_derush)
            self.btn_pause_derush.style().polish(self.btn_pause_derush)
            self.lbl_current_action.setText("Reprise du dérushage...")
            self._append_log("[Reprise] Dérushage repris.")
        else:
            self._active_worker.set_paused(True)
            self._pause_elapsed_timer()
            self.btn_pause_derush.setText("Reprendre")
            self.btn_pause_derush.setIcon(_make_play_icon())
            self.btn_pause_derush.setProperty("paused", "true")
            self.btn_pause_derush.style().unpolish(self.btn_pause_derush)
            self.btn_pause_derush.style().polish(self.btn_pause_derush)
            self.lbl_current_action.setText("En pause — CPU libéré (cliquez sur Reprendre)")
            self._append_log("[Pause] Dérushage mis en pause (CPU libéré entre les segments).")

    def _on_step_status(self, step_name: str, status_text: str) -> None:
        mapping = {
            "ingestion": (self.lbl_status_ingest, "Ingestion"),
            "audio": (self.lbl_status_audio, "Audio"),
            "transcription": (self.lbl_status_trans, "Transcription"),
        }
        if step_name in mapping:
            lbl, prefix = mapping[step_name]
            self._set_badge(lbl, prefix, status_text)

    def _notify_completion(self, title: str, message: str) -> None:
        if not self.chk_notify_sound.isChecked():
            return
        QApplication.beep()
        if self._tray_icon is not None:
            self._tray_icon.showMessage(title, message, QSystemTrayIcon.Information, 5000)

    def _on_derush_finished(self, state: dict[str, Any]) -> None:
        self._stop_elapsed_timer()
        self.btn_run_derush.setEnabled(True)
        self._reset_pause_button()
        self.lbl_current_action.setText("Dérushage & transcription terminés.")
        self.lbl_remaining.setText("Temps restant : 0 sec")
        self.list_queue.clear()
        self._refresh_projects_combo()
        if state.get("project_dir"):
            project_dir = Path(state["project_dir"])
            raw_batch = state.get("batch_project_dirs") or [str(project_dir)]
            self.batch_project_dirs = [Path(p) for p in raw_batch if Path(p).is_dir()]
            if not self.batch_project_dirs:
                self.batch_project_dirs = [project_dir]
            self._load_project(project_dir)
            if len(self.batch_project_dirs) > 1:
                self._append_log(
                    f"[Batch] {len(self.batch_project_dirs)} rushs prêts et combinables pour le squelette."
                )
                msg = (
                    f"{len(self.batch_project_dirs)} rushs traités et prêts pour le squelette combiné.\n"
                    f"Projet principal :\n{project_dir}"
                )
            else:
                msg = f"Projet prêt dans :\n{project_dir}"
            self._notify_completion("DeRushLab — Terminé", f"Projet prêt : {project_dir.name}")
            QMessageBox.information(self, "Dérushage terminé", msg)

    def _on_worker_failed(self, err_msg: str) -> None:
        self._stop_elapsed_timer()
        self.btn_run_derush.setEnabled(True)
        self._reset_pause_button()
        self.btn_generate_skeleton.setEnabled(True)
        self.btn_generate_skeleton.setText("Générer par Fil Rouge (avancé)")
        if hasattr(self, "btn_clean_derush"):
            self.btn_clean_derush.setEnabled(True)
            self.btn_clean_derush.setText("Dérush Propre (silences + répétitions)")
        if hasattr(self, "progress_story"):
            self.progress_story.setVisible(False)
        self.lbl_current_action.setText("Erreur.")
        self._append_log(f"[ERREUR] {err_msg}")
        QMessageBox.critical(self, "Erreur", err_msg)

    def _start_hw_scan(self) -> None:
        if self._hw_worker is not None and self._hw_worker.isRunning():
            return
        worker = HardwareScanWorker(self)
        worker.finished_ok.connect(self._on_hw_scan_done)
        self._hw_worker = worker
        worker.start()

    def _on_hw_scan_done(self, info: dict[str, Any]) -> None:
        self._hw_info = info
        gpus = info.get("gpus") or []
        gpu_txt = ", ".join(
            f"{g['name']}" + (f" ({g['vram_gb']} Go)" if g.get("vram_gb") else "")
            for g in gpus
        ) or "Aucun GPU dédié détecté"

        if info.get("cuda_12_ready") and info.get("has_nvidia_gpu"):
            self.lbl_hw_banner.setText(
                f"PC : {info['cpu_cores']} threads, {info['ram_gb']} Go RAM | GPU CUDA 12 prêt : {gpu_txt} "
                f"→ Modèle optimal : {info['recommended_model']}"
            )
            self.lbl_hw_banner.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 500;")
            self.btn_hw_optimize.setVisible(False)
            self._apply_hw_recommendation(info, silent=True)
        elif info.get("needs_cuda_install"):
            self.lbl_hw_banner.setText(
                f"PC : {info['cpu_cores']} threads, {info['ram_gb']} Go RAM | GPU : {gpu_txt} "
                "(CUDA 12 manquant : tourne actuellement sur CPU)"
            )
            self.lbl_hw_banner.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 500;")
            self.btn_hw_optimize.setVisible(True)
            if not self._hw_prompted and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
                self._hw_prompted = True
                self._prompt_auto_gpu_install(info)
        else:
            self.lbl_hw_banner.setText(
                f"PC : {info['cpu_cores']} threads, {info['ram_gb']} Go RAM | {gpu_txt} "
                f"→ Modèle recommandé : {info['recommended_model']} (CPU)"
            )
            self.lbl_hw_banner.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: 500;")
            self.btn_hw_optimize.setVisible(False)

    def _apply_hw_recommendation(self, info: dict[str, Any], *, silent: bool = False) -> None:
        rec_model = str(info.get("recommended_model", "medium"))
        rec_device = str(info.get("recommended_device", "auto"))
        rec_compute = str(info.get("recommended_compute_type", "auto"))
        idx = self.combo_whisper_model.findData(rec_model)
        if idx >= 0:
            self.combo_whisper_model.setCurrentIndex(idx)
        self.config.setdefault("transcription", {})["model_size"] = rec_model
        self.config["transcription"]["device"] = rec_device
        self.config["transcription"]["compute_type"] = rec_compute
        self._update_time_estimate()
        if not silent:
            QMessageBox.information(
                self,
                "Réglages appliqués",
                f"Modèle '{rec_model}' et mode '{rec_device}' appliqués.",
            )

    def _prompt_auto_gpu_install(self, info: dict[str, Any]) -> None:
        if info.get("needs_driver_install"):
            msg = (
                f"{info['summary']}\n\n"
                "Voulez-vous ouvrir le diagnostic PC pour lancer l'installation automatique ?"
            )
        else:
            msg = (
                f"{info['summary']}\n\n"
                "DeRushLab peut télécharger et installer automatiquement les composants CUDA 12 "
                "(~650 Mo, sans droits administrateur) pour accélérer la transcription ×10.\n\n"
                "Installer maintenant ?"
            )
        reply = QMessageBox.question(
            self,
            "Accélération GPU disponible",
            msg,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Yes:
            if info.get("needs_driver_install"):
                self._on_open_hw_dialog()
            else:
                self._start_cuda_install()

    def _on_open_hw_dialog(self) -> None:
        if not self._hw_info:
            self._hw_info = scan_hardware(_get_cuda_search_dirs())
            self._on_hw_scan_done(self._hw_info)

        info = self._hw_info
        dlg = QDialog(self)
        dlg.setWindowTitle("Diagnostic PC & Accélération GPU — DeRushLab")
        dlg.setMinimumWidth(520)
        layout = QVBoxLayout(dlg)
        layout.setSpacing(10)

        gpus = info.get("gpus") or []
        gpu_lines = "\n".join(
            f"  • {g['name']}" + (f" ({g['vram_gb']} Go VRAM)" if g.get("vram_gb") else "")
            for g in gpus
        ) or "  • Aucun GPU détecté"

        details = QLabel(
            f"Processeur : {info.get('cpu_name', '')} ({info.get('cpu_cores', 0)} threads)\n"
            f"Mémoire RAM : {info.get('ram_gb', 0)} Go\n"
            f"Carte(s) graphique(s) :\n{gpu_lines}\n"
            f"Pilote NVIDIA (nvidia-smi) : {'Détecté' if info.get('has_nvidia_driver') else 'Non détecté'}\n"
            f"Runtime CUDA 12 : {'Prêt' if info.get('cuda_12_ready') else 'Absent'}\n\n"
            f"Diagnostic : {info.get('summary', '')}"
        )
        details.setWordWrap(True)
        layout.addWidget(details)

        btns = QHBoxLayout()
        btn_apply = QPushButton(f"Appliquer '{info.get('recommended_model', 'small')}'")
        btn_apply.clicked.connect(lambda: (self._apply_hw_recommendation(info), dlg.accept()))
        btns.addWidget(btn_apply)

        if info.get("needs_driver_install"):
            btn_drv = QPushButton("Installer pilote + CUDA (winget)")
            btn_drv.setObjectName("PrimaryButton")
            btn_drv.clicked.connect(lambda: (dlg.accept(), self._start_driver_install()))
            btns.addWidget(btn_drv)
        elif info.get("needs_cuda_install"):
            btn_cuda = QPushButton("Installer accélération GPU (CUDA 12)")
            btn_cuda.setObjectName("PrimaryButton")
            btn_cuda.clicked.connect(lambda: (dlg.accept(), self._start_cuda_install()))
            btns.addWidget(btn_cuda)

        btn_rescan = QPushButton("Re-scanner")
        btn_rescan.clicked.connect(lambda: (dlg.accept(), self._start_hw_scan()))
        btns.addWidget(btn_rescan)
        layout.addLayout(btns)
        dlg.exec()

    def _start_cuda_install(self) -> None:
        self.btn_hw_optimize.setEnabled(False)
        self.progress_derush.setValue(0)
        self.lbl_current_action.setText("Installation automatique de CUDA 12...")
        self._append_log("[GPU] Téléchargement et installation automatique de CUDA 12...")

        worker = CudaInstallWorker(self)
        worker.progress.connect(self._on_derush_progress)
        worker.finished_ok.connect(self._on_cuda_install_done)
        worker.failed.connect(self._on_cuda_install_failed)
        self._active_worker = worker
        worker.start()

    def _on_cuda_install_done(self, dll_count: int) -> None:
        self.btn_hw_optimize.setEnabled(True)
        self.progress_derush.setValue(100)
        self.lbl_current_action.setText("Accélération GPU CUDA 12 prête.")
        self._append_log(f"[GPU] CUDA 12 installé ({dll_count} DLL dans {USER_CUDA_DIR}).")
        self._start_hw_scan()
        QMessageBox.information(
            self,
            "Accélération GPU installée",
            f"CUDA 12 est prêt ({dll_count} fichiers installés).\n"
            "Votre carte graphique NVIDIA sera maintenant utilisée automatiquement !",
        )

    def _on_cuda_install_failed(self, err_msg: str) -> None:
        self.btn_hw_optimize.setEnabled(True)
        self.lbl_current_action.setText("Échec installation CUDA.")
        self._append_log(f"[GPU ERREUR] {err_msg}")
        QMessageBox.critical(self, "Erreur installation GPU", err_msg)

    def _start_driver_install(self) -> None:
        self.lbl_current_action.setText("Installation du pilote/CUDA NVIDIA via winget...")
        self._append_log("[GPU] Lancement de winget install Nvidia.CUDA...")
        worker = DriverInstallWorker(self)
        worker.finished_ok.connect(
            lambda msg: (self._append_log(f"[GPU] {msg}"), self._start_hw_scan(), QMessageBox.information(self, "Terminé", msg))
        )
        worker.failed.connect(self._on_cuda_install_failed)
        self._active_worker = worker
        worker.start()

    def _on_show_credits(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Crédits — DeRushLab")
        dlg.setFixedSize(420, 390)
        layout = QVBoxLayout(dlg)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(10)

        icon_path = self._resolve_asset_path("assets/derushlab.png")
        if icon_path.is_file():
            lbl_logo = QLabel()
            lbl_logo.setAlignment(Qt.AlignCenter)
            lbl_logo.setPixmap(
                QPixmap(str(icon_path)).scaled(
                    72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            layout.addWidget(lbl_logo)

        version = str(self.config.get("app", {}).get("version", "0.2.0"))
        lbl_title = QLabel(f"DeRushLab • v{version}")
        lbl_title.setAlignment(Qt.AlignCenter)
        lbl_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        layout.addWidget(lbl_title)

        lbl_author = QLabel("Créé par Eralock")
        lbl_author.setAlignment(Qt.AlignCenter)
        lbl_author.setStyleSheet("font-size: 14px; font-weight: 600; color: #10B981;")
        layout.addWidget(lbl_author)

        theme_row = QHBoxLayout()
        theme_row.setSpacing(8)
        theme_row.addWidget(QLabel("Thème :"))
        combo_theme = QComboBox()
        combo_theme.setFixedWidth(200)
        for t_key, t_label in UI_THEMES:
            combo_theme.addItem(t_label, t_key)
        cur_idx = combo_theme.findData(getattr(self, "_ui_theme", "studio_nle"))
        combo_theme.setCurrentIndex(cur_idx if cur_idx >= 0 else 0)
        combo_theme.currentIndexChanged.connect(
            lambda: self._on_select_theme(str(combo_theme.currentData() or "studio_nle"))
        )
        theme_row.addWidget(combo_theme)
        layout.addLayout(theme_row)

        lbl_update_status = QLabel(f"Dépôt GitHub : {GITHUB_REPO}")
        lbl_update_status.setAlignment(Qt.AlignCenter)
        lbl_update_status.setWordWrap(True)
        lbl_update_status.setStyleSheet("font-size: 12px; color: #9CA3AF;")
        layout.addWidget(lbl_update_status)

        progress_update = QProgressBar()
        progress_update.setRange(0, 100)
        progress_update.setValue(0)
        progress_update.setFixedWidth(330)
        progress_update.setVisible(False)
        layout.addWidget(progress_update, alignment=Qt.AlignCenter)

        btn_update = QPushButton("Mise à jour auto (GitHub)")
        btn_update.setFixedWidth(240)
        layout.addWidget(btn_update, alignment=Qt.AlignCenter)

        btn_close = QPushButton("Fermer")
        btn_close.setObjectName("PrimaryButton")
        btn_close.setFixedWidth(160)
        btn_close.clicked.connect(dlg.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignCenter)

        state: dict[str, Any] = {"check_worker": None, "dl_worker": None}

        def _cleanup_workers() -> None:
            dl_w = state.get("dl_worker")
            if dl_w is not None and dl_w.isRunning():
                dl_w.cancel()
                dl_w.wait(1500)
            chk_w = state.get("check_worker")
            if chk_w is not None and chk_w.isRunning():
                chk_w.wait(1500)

        dlg.finished.connect(lambda _res: _cleanup_workers())

        def _start_download(info: ReleaseInfo) -> None:
            if not info.asset_url or not info.asset_name:
                QMessageBox.information(
                    dlg,
                    "Mise à jour disponible",
                    f"La version v{info.version} est disponible sur GitHub, "
                    "mais aucun installateur .exe n'est attaché.\n\n"
                    "Ouverture de la page GitHub Releases.",
                )
                QDesktopServices.openUrl(QUrl(info.html_url))
                return

            btn_update.setEnabled(False)
            btn_update.setText("Téléchargement en cours...")
            progress_update.setRange(0, 100)
            progress_update.setValue(0)
            progress_update.setVisible(True)
            lbl_update_status.setStyleSheet("font-size: 12px; color: #93C5FD;")
            lbl_update_status.setText(f"Téléchargement de {info.asset_name}...")

            dl_worker = UpdateDownloadWorker(info.asset_url, info.asset_name)
            state["dl_worker"] = dl_worker

            def _on_dl_progress(done: int, total: int) -> None:
                if total > 0:
                    pct = min(100, int((done * 100) / total))
                    done_mb = done / (1024 * 1024)
                    total_mb = total / (1024 * 1024)
                    progress_update.setRange(0, 100)
                    progress_update.setValue(pct)
                    lbl_update_status.setText(
                        f"Téléchargement : {pct}% ({done_mb:.1f} / {total_mb:.1f} Mo)"
                    )
                else:
                    progress_update.setRange(0, 0)
                    done_mb = done / (1024 * 1024)
                    lbl_update_status.setText(f"Téléchargement : {done_mb:.1f} Mo")

            def _on_dl_ok(installer_path_str: str) -> None:
                progress_update.setRange(0, 100)
                progress_update.setValue(100)
                lbl_update_status.setStyleSheet("font-size: 12px; color: #10B981;")
                lbl_update_status.setText("Téléchargement terminé. Lancement de l'installateur...")
                try:
                    if info.notes:
                        self._user_prefs["pending_update_notes"] = info.notes
                        save_user_prefs(self._user_prefs)
                    launch_installer(Path(installer_path_str))
                    dlg.accept()
                    self.close()
                except Exception as exc:
                    btn_update.setEnabled(True)
                    btn_update.setText("Mise à jour auto (GitHub)")
                    progress_update.setVisible(False)
                    lbl_update_status.setStyleSheet("font-size: 12px; color: #F87171;")
                    lbl_update_status.setText(f"Erreur au lancement : {exc}")

            def _on_dl_fail(err: str) -> None:
                btn_update.setEnabled(True)
                btn_update.setText("Mise à jour auto (GitHub)")
                progress_update.setVisible(False)
                lbl_update_status.setStyleSheet("font-size: 12px; color: #F87171;")
                lbl_update_status.setText(err)

            dl_worker.progress.connect(_on_dl_progress)
            dl_worker.finished_ok.connect(_on_dl_ok)
            dl_worker.failed.connect(_on_dl_fail)
            dl_worker.start()

        def _on_check_clicked() -> None:
            btn_update.setEnabled(False)
            btn_update.setText("Vérification...")
            progress_update.setRange(0, 0)
            progress_update.setVisible(True)
            lbl_update_status.setStyleSheet("font-size: 12px; color: #93C5FD;")
            lbl_update_status.setText("Vérification de la dernière version sur GitHub...")

            chk_worker = UpdateCheckWorker(version, GITHUB_REPO)
            state["check_worker"] = chk_worker

            def _on_check_ok(info: ReleaseInfo) -> None:
                progress_update.setVisible(False)
                progress_update.setRange(0, 100)
                btn_update.setEnabled(True)
                btn_update.setText("Mise à jour auto (GitHub)")

                if not info.update_available:
                    lbl_update_status.setStyleSheet("font-size: 12px; color: #10B981;")
                    lbl_update_status.setText(
                        f"Vous utilisez déjà la dernière version (v{version})."
                    )
                    return

                size_mb = (
                    f" ({info.asset_size / (1024 * 1024):.1f} Mo)"
                    if info.asset_size > 0
                    else ""
                )
                lbl_update_status.setStyleSheet("font-size: 12px; color: #FBBF24;")
                lbl_update_status.setText(
                    f"Nouvelle version disponible : v{info.version}{size_mb}"
                )
                reply = QMessageBox.question(
                    dlg,
                    "Mise à jour disponible",
                    f"Une nouvelle version de DeRushLab est disponible :\n"
                    f"• Version actuelle : v{version}\n"
                    f"• Nouvelle version : v{info.version}{size_mb}\n\n"
                    f"Télécharger et lancer la mise à jour maintenant ?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if reply == QMessageBox.Yes:
                    _start_download(info)

            def _on_check_fail(err: str) -> None:
                progress_update.setVisible(False)
                progress_update.setRange(0, 100)
                btn_update.setEnabled(True)
                btn_update.setText("Mise à jour auto (GitHub)")
                lbl_update_status.setStyleSheet("font-size: 12px; color: #F87171;")
                lbl_update_status.setText(err)

            chk_worker.finished_ok.connect(_on_check_ok)
            chk_worker.failed.connect(_on_check_fail)
            chk_worker.start()

        btn_update.clicked.connect(_on_check_clicked)
        dlg.exec()

    def _resolve_asset_path(self, rel_path: str) -> Path:
        candidate = APP_DIR / rel_path
        return candidate if candidate.is_file() else (BUNDLE_DIR / rel_path)

    def _get_templates_path(self) -> Path:
        raw = Path(self.config.get("story_engine", {}).get("templates_path", "templates/story_arcs.json"))
        if raw.is_absolute():
            return raw
        if (APP_DIR / raw).is_file():
            return APP_DIR / raw
        return BUNDLE_DIR / raw

    def _load_story_arc_presets(self) -> None:
        self.combo_arc_preset.clear()
        t_path = self._get_templates_path()
        if not t_path.is_file():
            return
        with t_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        for arc in data.get("arcs", []):
            self.combo_arc_preset.addItem(f"{arc.get('name', arc.get('id'))} ({arc.get('id')})", arc.get("id"))
        if self.combo_arc_preset.count() > 0:
            self._on_apply_preset()

    def _on_apply_preset(self) -> None:
        arc_id = self.combo_arc_preset.currentData()
        if not arc_id:
            return
        raw_arc = load_story_arc_preset(self._get_templates_path(), arc_id)
        norm = normalize_story_arc(
            raw_arc,
            default_target_duration_sec=float(self.config.get("story_engine", {}).get("target_duration_sec", 180)),
        )
        self.edit_story_title.setText(norm["titre_projet"])
        self.spin_target_minutes.setValue(round(norm["duree_cible_sec"] / 60.0, 2))
        self.table_steps.setRowCount(0)
        for step in norm["etapes"]:
            self._append_story_step_row(step)

    def _append_story_step_row(self, step: dict[str, Any]) -> None:
        row = self.table_steps.rowCount()
        self.table_steps.insertRow(row)
        self.table_steps.setItem(row, 0, QTableWidgetItem(str(step.get("ordre", row + 1))))
        self.table_steps.setItem(row, 1, QTableWidgetItem(str(step.get("nom_etape", ""))))
        self.table_steps.setItem(row, 2, QTableWidgetItem(str(step.get("objectif_narratif", ""))))
        crit = ", ".join(str(c) for c in step.get("criteres_selection", []))
        self.table_steps.setItem(row, 3, QTableWidgetItem(crit))
        if "duree_minutes" in step:
            mins = float(step["duree_minutes"])
        else:
            target_min = float(self.spin_target_minutes.value() or 1.0)
            pct = float(step.get("part_duree_pct", 20.0))
            mins = round((pct / 100.0) * target_min, 2)
        self.table_steps.setItem(row, 4, QTableWidgetItem(f"{mins:g}"))

    def _on_add_story_step(self) -> None:
        next_ordre = self.table_steps.rowCount() + 1
        self._append_story_step_row(
            {
                "ordre": next_ordre,
                "nom_etape": f"Nouvelle étape {next_ordre}",
                "objectif_narratif": "",
                "criteres_selection": [],
                "duree_minutes": 2.0,
            }
        )

    def _on_remove_story_step(self) -> None:
        row = self.table_steps.currentRow()
        if row >= 0:
            self.table_steps.removeRow(row)

    def _collect_custom_story_arc(self) -> dict[str, Any]:
        raw_etapes: list[dict[str, Any]] = []
        total_min = 0.0
        for row in range(self.table_steps.rowCount()):
            ordre_txt = self.table_steps.item(row, 0).text() if self.table_steps.item(row, 0) else str(row + 1)
            nom = self.table_steps.item(row, 1).text() if self.table_steps.item(row, 1) else f"Étape {row + 1}"
            obj = self.table_steps.item(row, 2).text() if self.table_steps.item(row, 2) else ""
            crit_txt = self.table_steps.item(row, 3).text() if self.table_steps.item(row, 3) else ""
            min_txt = self.table_steps.item(row, 4).text() if self.table_steps.item(row, 4) else "1"
            try:
                mins = max(0.0, float(min_txt.strip().replace(",", ".")))
            except ValueError:
                mins = 0.0
            total_min += mins
            raw_etapes.append(
                {
                    "ordre": int(float(ordre_txt)),
                    "nom_etape": nom.strip(),
                    "objectif_narratif": obj.strip(),
                    "criteres_selection": [c.strip() for c in crit_txt.split(",") if c.strip()],
                    "_mins": mins,
                }
            )
        if total_min <= 0.0:
            total_min = float(self.spin_target_minutes.value() or 1.0)
        etapes = []
        for item in raw_etapes:
            mins = float(item.pop("_mins"))
            item["part_duree_pct"] = round((mins / total_min) * 100.0, 2) if total_min > 0 else 0.0
            etapes.append(item)
        return {
            "arc_id": str(self.combo_arc_preset.currentData() or "custom"),
            "titre_projet": self.edit_story_title.text().strip() or "Projet Vidéo",
            "duree_cible_minutes": round(total_min, 2),
            "etapes": etapes,
        }

    def _init_llm_controls(self) -> None:
        saved_provider = str(self._user_prefs.get("llm_provider") or "gemini").strip().lower()
        if saved_provider not in LLM_PROVIDERS:
            saved_provider = "gemini"
        idx = self.combo_llm_provider.findData(saved_provider)
        if idx >= 0:
            self.combo_llm_provider.setCurrentIndex(idx)

        self._populate_default_llm_models(saved_provider)
        saved_model = str(self._user_prefs.get("llm_model") or "").strip()
        if saved_model:
            self.combo_llm_model.setCurrentText(saved_model)

        saved_keys = self._user_prefs.get("llm_api_keys")
        if isinstance(saved_keys, dict):
            self.edit_llm_api_key.setText(str(saved_keys.get(saved_provider) or ""))

        self.combo_llm_provider.currentIndexChanged.connect(self._on_llm_provider_changed)
        self.combo_llm_model.currentTextChanged.connect(self._on_llm_model_changed)
        self.edit_llm_api_key.textChanged.connect(self._on_llm_api_key_changed)
        self._update_llm_status_label()

    def _populate_default_llm_models(self, provider: str) -> None:
        preset = LLM_PROVIDERS.get(provider, LLM_PROVIDERS["gemini"])
        self.combo_llm_model.blockSignals(True)
        self.combo_llm_model.clear()
        if provider == "local":
            rec = recommend_local_model(getattr(self, "_hw_info", None))
            for m_key, m_info in LOCAL_MODELS.items():
                self.combo_llm_model.addItem(m_info["label"], m_key)
            rec_idx = self.combo_llm_model.findData(rec)
            self.combo_llm_model.setCurrentIndex(rec_idx if rec_idx >= 0 else 0)
            self.combo_llm_model.setEditable(False)
        else:
            self.combo_llm_model.setEditable(True)
            models = list(preset.get("default_models") or [preset["default_model"]])
            self.combo_llm_model.addItems(models)
            self.combo_llm_model.setCurrentText(str(preset["default_model"]))
        self.combo_llm_model.blockSignals(False)

    def _current_local_model_key(self) -> str:
        data = self.combo_llm_model.currentData()
        if data and str(data) in LOCAL_MODELS:
            return str(data)
        txt = self.combo_llm_model.currentText().strip()
        if txt in LOCAL_MODELS:
            return txt
        return recommend_local_model(getattr(self, "_hw_info", None))

    def _update_llm_status_label(self) -> None:
        provider = str(self.combo_llm_provider.currentData() or "gemini")
        is_local = provider == "local"
        self.edit_llm_api_key.setEnabled(not is_local)
        self.btn_llm_refresh_models.setVisible(not is_local)
        if is_local:
            self.edit_llm_api_key.setPlaceholderText("Aucune clé API requise (100% local)")
            self.btn_llm_get_key.setText("Télécharger modèle")
        else:
            self.edit_llm_api_key.setPlaceholderText("Clé API (sauvegardée localement sur ce PC)")
            self.btn_llm_get_key.setText("Clé gratuite")

        if hasattr(self, "chk_force_deterministic") and self.chk_force_deterministic.isChecked():
            self.lbl_llm_status.setText("● Mode hors-ligne activé — sélection basique")
            self.lbl_llm_status.setStyleSheet("color: #9CA3AF; font-size: 12px; font-weight: 500;")
            return

        if is_local:
            m_key = self._current_local_model_key()
            has_model = is_local_model_downloaded(m_key)
            has_bin = resolve_llama_server_bin(APP_DIR) is not None
            size_gb = LOCAL_MODELS[m_key]["size_gb"]
            if has_model and has_bin:
                self.btn_llm_get_key.setText("IA locale prête")
                self.lbl_llm_status.setText(f"● IA locale prête ({m_key})")
                self.lbl_llm_status.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 500;")
            elif has_model and not has_bin:
                self.btn_llm_get_key.setText("Installer llama-server")
                self.lbl_llm_status.setText(f"● Modèle {m_key} prêt — cliquez sur « Installer llama-server » (~30 Mo)")
                self.lbl_llm_status.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 500;")
            else:
                self.btn_llm_get_key.setText("Télécharger modèle" if has_bin else "Installer IA locale")
                self.lbl_llm_status.setText(f"● Modèle {m_key} à télécharger (~{size_gb} Go)")
                self.lbl_llm_status.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 500;")
            return

        preset = LLM_PROVIDERS.get(provider, LLM_PROVIDERS["gemini"])
        api_key = self.edit_llm_api_key.text().strip()
        env_key = os.environ.get(str(preset.get("api_key_env") or ""), "").strip()
        if api_key or env_key:
            model = self.combo_llm_model.currentText().strip() or str(preset["default_model"])
            src = "clé configurée" if api_key else f"env {preset['api_key_env']}"
            self.lbl_llm_status.setText(f"● IA active ({provider} / {model} — {src})")
            self.lbl_llm_status.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 500;")
        else:
            self.lbl_llm_status.setText("● Sans clé — mode secours basique")
            self.lbl_llm_status.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 500;")

    def _on_llm_provider_changed(self) -> None:
        provider = str(self.combo_llm_provider.currentData() or "gemini")
        self._user_prefs["llm_provider"] = provider
        self._populate_default_llm_models(provider)
        saved_keys = self._user_prefs.get("llm_api_keys")
        key_val = str(saved_keys.get(provider) or "") if isinstance(saved_keys, dict) else ""
        self.edit_llm_api_key.blockSignals(True)
        self.edit_llm_api_key.setText(key_val)
        self.edit_llm_api_key.blockSignals(False)
        self._user_prefs["llm_model"] = self.combo_llm_model.currentText().strip()
        save_user_prefs(self._user_prefs)
        self._update_llm_status_label()
        if key_val.strip():
            self._models_debounce_timer.start()

    def _on_llm_model_changed(self, text: str) -> None:
        self._user_prefs["llm_model"] = text.strip()
        save_user_prefs(self._user_prefs)
        self._update_llm_status_label()

    def _on_llm_api_key_changed(self, text: str) -> None:
        provider = str(self.combo_llm_provider.currentData() or "gemini")
        saved_keys = self._user_prefs.get("llm_api_keys")
        if not isinstance(saved_keys, dict):
            saved_keys = {}
        saved_keys[provider] = text.strip()
        self._user_prefs["llm_api_keys"] = saved_keys
        save_user_prefs(self._user_prefs)
        self._update_llm_status_label()
        if len(text.strip()) >= 12:
            self._models_debounce_timer.start()

    def _on_open_llm_key_url(self) -> None:
        provider = str(self.combo_llm_provider.currentData() or "gemini")
        if provider == "local":
            self._on_download_local_model()
            return
        preset = LLM_PROVIDERS.get(provider, LLM_PROVIDERS["gemini"])
        url = str(preset.get("key_url") or "https://aistudio.google.com/apikey")
        QDesktopServices.openUrl(QUrl(url))

    def _on_download_local_model(self) -> None:
        if self._local_dl_worker is not None and self._local_dl_worker.isRunning():
            return
        model_key = self._current_local_model_key()
        need_server = resolve_llama_server_bin(APP_DIR) is None
        need_model = not is_local_model_downloaded(model_key)
        if not need_server and not need_model:
            self._update_llm_status_label()
            QMessageBox.information(self, "IA Locale", f"Le moteur llama-server et le modèle '{model_key}' sont déjà prêts.")
            return

        hw = getattr(self, "_hw_info", None) or {}
        prefer_gpu = bool(hw.get("gpus"))
        self.btn_llm_get_key.setEnabled(False)
        self.lbl_llm_status.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: 500;")
        self.lbl_llm_status.setText(
            "Installation de llama-server..." if need_server else f"Téléchargement de {model_key}..."
        )
        worker = LocalModelDownloadWorker(
            model_key,
            need_server=need_server,
            need_model=need_model,
            prefer_gpu=prefer_gpu,
        )

        def _on_prog(label: str, done: int, total: int) -> None:
            if label == "llama-server":
                done_mb = done / (1024 ** 2)
                if total > 0:
                    pct = min(100, int((done * 100) / total))
                    tot_mb = total / (1024 ** 2)
                    self.lbl_llm_status.setText(f"Installation llama-server : {pct}% ({done_mb:.1f} / {tot_mb:.1f} Mo)")
                else:
                    self.lbl_llm_status.setText(f"Installation llama-server : {done_mb:.1f} Mo")
            else:
                done_gb = done / (1024 ** 3)
                if total > 0:
                    pct = min(100, int((done * 100) / total))
                    tot_gb = total / (1024 ** 3)
                    self.lbl_llm_status.setText(f"Téléchargement {label} : {pct}% ({done_gb:.2f} / {tot_gb:.2f} Go)")
                else:
                    self.lbl_llm_status.setText(f"Téléchargement {label} : {done_gb:.2f} Go")

        def _on_done(_key: str, _path: str) -> None:
            self.btn_llm_get_key.setEnabled(True)
            self._update_llm_status_label()

        def _on_fail(err: str) -> None:
            self.btn_llm_get_key.setEnabled(True)
            self.lbl_llm_status.setStyleSheet("color: #F87171; font-size: 12px; font-weight: 500;")
            self.lbl_llm_status.setText(f"Échec installation : {err}")

        worker.progress.connect(_on_prog)
        worker.finished_ok.connect(_on_done)
        worker.failed.connect(_on_fail)
        self._local_dl_worker = worker
        worker.start()

    def _fetch_llm_models(self) -> None:
        provider = str(self.combo_llm_provider.currentData() or "gemini")
        api_key = self.edit_llm_api_key.text().strip()
        preset = LLM_PROVIDERS.get(provider, LLM_PROVIDERS["gemini"])
        if not api_key:
            self._populate_default_llm_models(provider)
            self._update_llm_status_label()
            return
        if self._models_worker is not None and self._models_worker.isRunning():
            return
        self.btn_llm_refresh_models.setEnabled(False)
        self.btn_llm_refresh_models.setText("...")
        worker = ModelsFetchWorker(provider, api_key, base_url=str(preset["base_url"]))
        worker.finished_ok.connect(self._on_llm_models_fetched)
        self._models_worker = worker
        worker.start()

    def _on_llm_models_fetched(self, provider: str, models: list[str]) -> None:
        self.btn_llm_refresh_models.setEnabled(True)
        self.btn_llm_refresh_models.setText("Rafraîchir")
        current_provider = str(self.combo_llm_provider.currentData() or "gemini")
        if provider != current_provider or not models:
            return
        current_model = self.combo_llm_model.currentText().strip()
        self.combo_llm_model.blockSignals(True)
        self.combo_llm_model.clear()
        self.combo_llm_model.addItems(models)
        if current_model in models:
            self.combo_llm_model.setCurrentText(current_model)
        else:
            self.combo_llm_model.setCurrentIndex(0)
        self.combo_llm_model.blockSignals(False)
        self._user_prefs["llm_model"] = self.combo_llm_model.currentText().strip()
        save_user_prefs(self._user_prefs)
        self._update_llm_status_label()

    def _on_generate_skeleton(self) -> None:
        if not self.current_project_dir:
            QMessageBox.warning(self, "Projet requis", "Ouvrez ou lancez d'abord un projet dans la page 1.")
            return

        custom_arc = self._collect_custom_story_arc()
        kw_raw = self.edit_priority_keywords.text().strip()
        priority_keywords = [k.strip() for k in kw_raw.split(",") if k.strip()]

        story_cfg = copy.deepcopy(self.config)
        force_offline = self.chk_force_deterministic.isChecked()
        if not force_offline:
            provider = str(self.combo_llm_provider.currentData() or "gemini")
            preset = LLM_PROVIDERS.get(provider, LLM_PROVIDERS["gemini"])
            if provider == "local":
                model_name = self._current_local_model_key()
                api_key = "local"
            else:
                model_name = self.combo_llm_model.currentText().strip() or str(preset["default_model"])
                api_key = self.edit_llm_api_key.text().strip()
            story_cfg.setdefault("llm", {}).update(
                {
                    "provider": provider,
                    "base_url": str(preset["base_url"]),
                    "model": model_name,
                    "api_key": api_key,
                    "api_key_env": str(preset["api_key_env"]),
                }
            )

        self.btn_generate_skeleton.setEnabled(False)
        self.btn_generate_skeleton.setText("Génération en cours... 0%")
        self.progress_story.setValue(0)
        self.progress_story.setFormat("Squelette : %p%")
        self.progress_story.setVisible(True)
        self._set_badge(self.lbl_status_story, "Squelette", "0%")
        target_dirs = (
            [str(p) for p in self.batch_project_dirs if p.is_dir()]
            if len(self.batch_project_dirs) > 1
            else [str(self.current_project_dir)]
        )
        worker = StoryWorker(
            str(self.current_project_dir),
            story_cfg,
            custom_arc,
            priority_keywords=priority_keywords,
            include_broll=self.chk_include_broll.isChecked(),
            force_deterministic=force_offline,
            project_dirs=target_dirs,
        )
        worker.log.connect(self._append_log)
        worker.progress.connect(self._on_story_progress)
        worker.finished_ok.connect(self._on_story_finished)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_run_clean_derush(self) -> None:
        if not self.current_project_dir:
            QMessageBox.warning(self, "Projet requis", "Ouvrez ou lancez d'abord un projet dans la page 1.")
            return
        self.btn_clean_derush.setEnabled(False)
        self.btn_generate_skeleton.setEnabled(False)
        self.btn_clean_derush.setText("Dérush Propre en cours... 0%")
        self.progress_story.setValue(0)
        self.progress_story.setFormat("Dérush Propre : %p%")
        self.progress_story.setVisible(True)
        self._set_badge(self.lbl_status_story, "Dérush", "0%")
        worker = StoryWorker(
            str(self.current_project_dir),
            self.config,
            {},
            clean_derush=True,
        )
        worker.log.connect(self._append_log)
        worker.progress.connect(self._on_story_progress)
        worker.finished_ok.connect(self._on_story_finished)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_story_progress(self, pct: int, detail: str) -> None:
        clamped = max(0, min(100, int(pct)))
        self.progress_story.setValue(clamped)
        self.progress_story.setFormat(f"Squelette : {clamped}% ({detail})")
        if not self.btn_clean_derush.isEnabled() and self.btn_clean_derush.text().startswith("Dérush"):
            self.btn_clean_derush.setText(f"Dérush Propre... {clamped}% ({detail})")
        else:
            self.btn_generate_skeleton.setText(f"Génération en cours... {clamped}% ({detail})")
        self._set_badge(self.lbl_status_story, "Squelette", f"{clamped}%")

    def _on_story_finished(self, skeleton: dict[str, Any]) -> None:
        self.btn_generate_skeleton.setEnabled(True)
        self.btn_generate_skeleton.setText("Générer par Fil Rouge (avancé)")
        self.btn_clean_derush.setEnabled(True)
        self.btn_clean_derush.setText("Dérush Propre (silences + répétitions)")
        self.progress_story.setValue(100)
        self.progress_story.setVisible(False)
        self._set_badge(self.lbl_status_story, "Squelette", "OK")
        self.current_skeleton = skeleton
        self._populate_skeleton_tab(skeleton)
        self._switch_page(3)

    def _populate_skeleton_tab(self, skeleton: dict[str, Any]) -> None:
        self.list_alerts.clear()
        for alerte in skeleton.get("alertes") or []:
            self.list_alerts.addItem(f"⚠️ {alerte}")
        if self.list_alerts.count() == 0:
            self.list_alerts.addItem("Aucune alerte : toutes les étapes sont couvertes.")

        plans = skeleton.get("plans") or []
        self.table_plans.setUpdatesEnabled(False)
        try:
            self.table_plans.setRowCount(len(plans))
            for row, plan in enumerate(plans):
                chk_item = QTableWidgetItem()
                chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                chk_item.setCheckState(Qt.Checked if plan.get("enabled", True) else Qt.Unchecked)
                self.table_plans.setItem(row, 0, chk_item)

                resume_txt = str(plan.get("resume", ""))
                if plan.get("source_name"):
                    resume_txt = f"[{plan['source_name']}] {resume_txt}"
                for col, val in (
                    (1, str(plan.get("plan_index", row + 1))),
                    (2, str(plan.get("nom_etape", ""))),
                    (3, str(plan.get("start_tc", ""))),
                    (4, str(plan.get("end_tc", ""))),
                    (5, str(plan.get("duree_sec", 0.0))),
                    (6, str(plan.get("score", 0.0))),
                    (7, resume_txt),
                    (8, str(plan.get("note_montage", ""))),
                ):
                    item = QTableWidgetItem(val)
                    if col in (1, 2, 5, 6):
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table_plans.setItem(row, col, item)
        finally:
            self.table_plans.setUpdatesEnabled(True)

        yt_info = skeleton.get("youtube") or generate_youtube_chapters(skeleton)
        self.txt_youtube_preview.setPlainText(yt_info.get("formatted_text", ""))

    def _on_copy_youtube(self) -> None:
        text = self.txt_youtube_preview.toPlainText().strip()
        if not text:
            return
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copié", "Les chapitres et le résumé YouTube ont été copiés.")

    def _move_selected_plan(self, delta: int) -> None:
        row = self.table_plans.currentRow()
        if row < 0:
            return
        target = row + delta
        if target < 0 or target >= self.table_plans.rowCount():
            return
        plans = self.current_skeleton.get("plans") or []
        if row < len(plans) and target < len(plans):
            plans[row], plans[target] = plans[target], plans[row]
            for idx, plan in enumerate(plans, start=1):
                plan["plan_index"] = idx
            self._populate_skeleton_tab(self.current_skeleton)
            self.table_plans.selectRow(target)

    def _on_save_plan_edits(self) -> None:
        if not self.current_project_dir or not self.current_skeleton:
            return
        plans = self.current_skeleton.get("plans") or []
        updated_plans = []
        for row in range(min(self.table_plans.rowCount(), len(plans))):
            plan = copy.deepcopy(plans[row])
            plan["enabled"] = self.table_plans.item(row, 0).checkState() == Qt.Checked
            start_tc = self.table_plans.item(row, 3).text().strip()
            end_tc = self.table_plans.item(row, 4).text().strip()
            start_sec = _parse_timecode_to_seconds(start_tc)
            end_sec = _parse_timecode_to_seconds(end_tc)
            if start_sec is not None and end_sec is not None and end_sec > start_sec:
                plan["start_sec"] = start_sec
                plan["end_sec"] = end_sec
                plan["start_tc"] = format_timecode(start_sec)
                plan["end_tc"] = format_timecode(end_sec)
                plan["duree_sec"] = round(end_sec - start_sec, 3)
            plan["resume"] = self.table_plans.item(row, 7).text().strip()
            plan["note_montage"] = self.table_plans.item(row, 8).text().strip()
            if plan["enabled"]:
                updated_plans.append(plan)

        for idx, plan in enumerate(updated_plans, start=1):
            plan["plan_index"] = idx

        self.current_skeleton["plans"] = updated_plans
        self.current_skeleton["plan_count"] = len(updated_plans)
        self.current_skeleton["duree_selectionnee_sec"] = round(
            sum(float(p["duree_sec"]) for p in updated_plans), 3
        )
        self.current_skeleton["youtube"] = generate_youtube_chapters(self.current_skeleton)
        atomic_write_json(self.current_project_dir / STORY_SKELETON_FILENAME, self.current_skeleton)
        self._populate_skeleton_tab(self.current_skeleton)
        QMessageBox.information(self, "Enregistré", "Les modifications du squelette ont été sauvegardées.")

    def _launch_media_preview(self, start_sec: float) -> None:
        if not self.current_state:
            return
        media_path = self.current_state.get("source", {}).get("media_path", "")
        if not media_path or not Path(media_path).is_file():
            QMessageBox.warning(self, "Média introuvable", f"Fichier vidéo source introuvable : {media_path}")
            return

        ffplay_bin = _resolve_ffplay(self.config)
        if ffplay_bin:
            subprocess.Popen([ffplay_bin, "-ss", str(start_sec), "-autoexit", media_path])
            return

        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(media_path))
        if not opened:
            QMessageBox.warning(
                self,
                "Lecteur indisponible",
                "Ni ffplay ni le lecteur vidéo par défaut n'ont pu ouvrir la vidéo.",
            )

    def _on_preview_plan(self) -> None:
        row = self.table_plans.currentRow()
        plans = self.current_skeleton.get("plans") or []
        if row < 0 or row >= len(plans):
            QMessageBox.information(self, "Sélection requise", "Sélectionnez un plan dans le tableau.")
            return
        self._launch_media_preview(float(plans[row]["start_sec"]))

    def _resolve_export_output_dir(self, cfg: dict[str, Any] | None = None) -> Path:
        data = cfg if cfg is not None else self.config
        raw_out = Path(data.get("export", {}).get("output_dir", "./exports"))
        if raw_out.is_absolute():
            return raw_out
        if getattr(sys, "frozen", False):
            return Path.home() / "Documents" / "DeRushLab" / "exports"
        return (APP_DIR / raw_out).resolve()

    def _on_open_exports_dir(self) -> None:
        target = self._resolve_export_output_dir()
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _on_export(self, formats: tuple[str, ...]) -> None:
        if not self.current_project_dir:
            QMessageBox.warning(self, "Projet requis", "Ouvrez ou générez d'abord un projet.")
            return
        cfg = copy.deepcopy(self.config)
        out_dir = self._resolve_export_output_dir(cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.setdefault("export", {})["output_dir"] = str(out_dir)

        # Export direct SRT/VTT sans nécessiter de squelette
        if set(formats).issubset({"srt", "vtt"}):
            try:
                res: dict[str, str] = {}
                for fmt in formats:
                    p = Path(export_subtitles(self.current_project_dir, cfg, fmt=fmt))
                    if not p.is_file() or p.stat().st_size == 0:
                        raise RuntimeError(f"Export {fmt.upper()} introuvable ou vide : {p}")
                    res[fmt] = str(p.resolve())
                self._on_export_finished(res)
            except Exception as exc:
                self._on_worker_failed(str(exc))
            return

        worker = ExportWorker(
            str(self.current_project_dir),
            cfg,
            formats,
            jump_cut_min_silence_sec=self.spin_export_silence_min.value(),
            jump_cut_noise_db=self.spin_export_noise_db.value(),
        )
        worker.log.connect(self._append_log)
        worker.finished_ok.connect(self._on_export_finished)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_export_finished(self, result: dict[str, str]) -> None:
        lines = [f"{fmt.upper()} : {path}" for fmt, path in result.items()]
        self.lbl_export_result.setText("\n".join(lines))
        first_path = next(iter(result.values()), "")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Export terminé")
        box.setText("\n".join(lines))
        btn_open = box.addButton("Ouvrir le dossier", QMessageBox.ActionRole)
        box.addButton("OK", QMessageBox.AcceptRole)
        box.exec()
        if box.clickedButton() == btn_open and first_path:
            folder = Path(first_path).parent
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


    def _on_select_theme(self, theme_key: str) -> None:
        valid_themes = {k for k, _ in UI_THEMES}
        self._ui_theme = theme_key if theme_key in valid_themes else "studio_nle"
        self._user_prefs["ui_theme"] = self._ui_theme
        save_user_prefs(self._user_prefs)
        current_key = str(self.combo_font_size.currentData() or "normal")
        self._apply_font_size(current_key, persist=False)

    def _on_font_size_changed(self) -> None:
        key = str(self.combo_font_size.currentData() or "normal")
        self._apply_font_size(key, persist=True)

    def _apply_font_size(self, size_key: str, *, persist: bool = True) -> None:
        preset = next((p for p in FONT_SIZE_PRESETS if p[0] == size_key), FONT_SIZE_PRESETS[1])
        key, _label, base_px = preset
        small_px = max(10, base_px - 1)
        theme = getattr(self, "_ui_theme", "studio_nle")
        self.setStyleSheet(build_studio_qss(base_px, theme=theme))
        if hasattr(self, "txt_logs"):
            self.txt_logs.setStyleSheet(f"font-family: Consolas, monospace; font-size: {small_px}px;")
        if hasattr(self, "lbl_active_project"):
            self.lbl_active_project.setStyleSheet(f"color: #9CA3AF; font-size: {max(10, base_px - 2)}px;")
        for attr in ("lbl_search_count", "lbl_export_result"):
            lbl = getattr(self, attr, None)
            if lbl is not None:
                lbl.setStyleSheet(f"color: #9CA3AF; font-size: {small_px}px;")
        if hasattr(self, "lbl_time_estimate"):
            self.lbl_time_estimate.setStyleSheet(
                f"color: #93C5FD; font-size: {small_px}px; font-weight: 500;"
            )
        if hasattr(self, "combo_font_size"):
            idx = self.combo_font_size.findData(key)
            if idx >= 0 and self.combo_font_size.currentIndex() != idx:
                self.combo_font_size.blockSignals(True)
                self.combo_font_size.setCurrentIndex(idx)
                self.combo_font_size.blockSignals(False)
        if persist:
            self._user_prefs["font_size"] = key
            save_user_prefs(self._user_prefs)

    def _check_post_update_notice(self) -> None:
        current_version = str(self.config.get("app", {}).get("version", "0.2.0")).strip()
        last_seen = str(self._user_prefs.get("last_seen_version") or "").strip()
        pending_notes = str(self._user_prefs.get("pending_update_notes") or "").strip()

        if not last_seen:
            self._user_prefs["last_seen_version"] = current_version
            save_user_prefs(self._user_prefs)
            return

        if is_newer_version(current_version, last_seen):
            notes_text = get_changelog_for_version(current_version, pending_notes)
            self._user_prefs["last_seen_version"] = current_version
            self._user_prefs.pop("pending_update_notes", None)
            save_user_prefs(self._user_prefs)
            self._show_whats_new_dialog(current_version, notes_text)

    def _show_whats_new_dialog(self, version: str, notes: str) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Mise à jour réussie — DeRushLab v{version}")
        dlg.setMinimumSize(460, 300)
        layout = QVBoxLayout(dlg)
        layout.setSpacing(10)

        lbl_head = QLabel(f"DeRushLab a bien été mis à jour en v{version} !")
        lbl_head.setStyleSheet("font-size: 16px; font-weight: 700; color: #10B981;")
        layout.addWidget(lbl_head)

        lbl_sub = QLabel("Nouveautés et correctifs inclus dans cette version :")
        lbl_sub.setStyleSheet("color: #E5E7EB;")
        layout.addWidget(lbl_sub)

        txt_notes = QPlainTextEdit()
        txt_notes.setReadOnly(True)
        txt_notes.setPlainText(notes)
        layout.addWidget(txt_notes, stretch=1)

        btn_ok = QPushButton("Compris")
        btn_ok.setObjectName("PrimaryButton")
        btn_ok.setFixedWidth(140)
        btn_ok.clicked.connect(dlg.accept)
        layout.addWidget(btn_ok, alignment=Qt.AlignRight)
        dlg.exec()


def main() -> None:
    """Lance l'application desktop PySide6 avec animation de démarrage."""
    app = QApplication(sys.argv)
    window = MainWindow()
    logo_path = window._resolve_asset_path("assets/derushlab.png")
    version = str(window.config.get("app", {}).get("version", "0.2.0"))
    splash = SplashScreen(logo_path, version)

    def _after_splash() -> None:
        window.show()
        QTimer.singleShot(350, window._check_post_update_notice)

    splash.finished.connect(_after_splash)
    splash.start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
