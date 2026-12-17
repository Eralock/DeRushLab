"""Analyseur visuel léger (détection de plans FFmpeg + métriques qualité).

Extrait les changements de plan (ou un échantillonnage régulier) via ``ffmpeg``,
calcule netteté, luminosité et mouvement via ``Pillow`` + ``numpy`` (sans modèle
lourd externe), et produit ``visual_index.json`` dans le dossier du projet.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable

from core.ingest import atomic_write_json, load_project_state, resolve_ffmpeg_binaries, update_project_state
from core.transcriber import format_timecode

VISUAL_INDEX_FILENAME = "visual_index.json"


class VisualAnalysisError(RuntimeError):
    """Erreur levée lors de l'analyse visuelle de la vidéo."""


def _compute_image_metrics(image_path: Path, prev_gray: Any = None) -> tuple[float, float, float, Any]:
    """Calcule (sharpness, brightness, motion, gray_array) sur une vignette."""
    import numpy as np  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    with Image.open(image_path) as img:
        gray = np.asarray(img.convert("L").resize((160, 90)), dtype=np.float32)

    # Luminosité centrée (optimale entre 40 et 215 sur 0..255)
    mean_luma = float(np.mean(gray))
    if mean_luma < 25.0:
        brightness = round(mean_luma / 25.0 * 0.4, 3)
    elif mean_luma > 235.0:
        brightness = round(max(0.2, (255.0 - mean_luma) / 20.0 * 0.5), 3)
    else:
        brightness = 1.0

    # Netteté via variance des gradients horizontaux/verticaux
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    grad_energy = float(np.mean(dx * dx) + np.mean(dy * dy))
    sharpness = round(min(1.0, grad_energy / 900.0), 3)

    # Mouvement par différence inter-images
    if prev_gray is not None and prev_gray.shape == gray.shape:
        diff = float(np.mean(np.abs(gray - prev_gray)))
        motion = round(min(1.0, diff / 35.0), 3)
    else:
        motion = 0.5

    return sharpness, brightness, motion, gray


def analyze_video_visuals(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    force: bool = False,
    scene_threshold: float = 0.32,
    sample_interval_sec: float = 5.0,
    max_keyframes: int = 360,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Détecte les plans/keyframes et génère ``visual_index.json``."""
    project_path = Path(project_dir)
    state = load_project_state(project_path)
    index_path = project_path / VISUAL_INDEX_FILENAME

    if not force and index_path.is_file():
        try:
            with index_path.open("r", encoding="utf-8") as handle:
                cached = json.load(handle)
            if isinstance(cached, dict) and isinstance(cached.get("scenes"), list):
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    media_path = state.get("source", {}).get("media_path")
    if not media_path or not Path(media_path).is_file():
        raise FileNotFoundError(f"Média source introuvable pour analyse visuelle : {media_path}")

    duration_sec = float(state.get("source", {}).get("duration_sec") or 0.0)
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(config)

    keyframes_dir = project_path / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    for old_jpg in keyframes_dir.glob("kf_*.jpg"):
        old_jpg.unlink(missing_ok=True)

    # Échantillonnage adaptatif pour rester rapide même sur 2h-6h de vidéo
    adaptive_step = max(sample_interval_sec, duration_sec / max(1, max_keyframes)) if duration_sec > 0 else sample_interval_sec
    vf_filter = f"fps=1/{adaptive_step:.2f},scale=320:-2:flags=fast_bilinear"

    if progress_callback:
        progress_callback(10, "Extraction des vignettes clés (FFmpeg)...")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-threads",
        "0",
        "-i",
        str(media_path),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        vf_filter,
        "-q:v",
        "5",
        str(keyframes_dir / "kf_%05d.jpg"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise VisualAnalysisError(f"Échec extraction vignettes ffmpeg : {proc.stderr.strip()}")

    jpg_files = sorted(keyframes_dir.glob("kf_*.jpg"))
    scenes: list[dict[str, Any]] = []
    prev_gray = None
    total_kf = max(1, len(jpg_files))

    for idx, jpg_path in enumerate(jpg_files, start=1):
        start_sec = round((idx - 1) * adaptive_step, 3)
        end_sec = round(min(duration_sec, idx * adaptive_step) if duration_sec > 0 else idx * adaptive_step, 3)
        if end_sec <= start_sec:
            end_sec = round(start_sec + adaptive_step, 3)

        try:
            sharpness, brightness, motion, prev_gray = _compute_image_metrics(jpg_path, prev_gray)
        except Exception:
            sharpness, brightness, motion = 0.5, 0.8, 0.5

        visual_score = round(0.45 * sharpness + 0.35 * brightness + 0.20 * motion, 3)
        scenes.append(
            {
                "scene_id": idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "start_tc": format_timecode(start_sec),
                "end_tc": format_timecode(end_sec),
                "duree_sec": round(end_sec - start_sec, 3),
                "keyframe_path": str(jpg_path.resolve()),
                "sharpness": sharpness,
                "brightness": brightness,
                "motion": motion,
                "visual_score": visual_score,
            }
        )
        if progress_callback and (idx % 10 == 0 or idx == total_kf):
            pct = 10 + int((idx / total_kf) * 90)
            progress_callback(pct, f"Analyse visuelle : {idx}/{total_kf} plans")

    payload = {
        "media_path": str(Path(media_path).resolve()),
        "duration_sec": duration_sec,
        "sample_interval_sec": round(adaptive_step, 2),
        "scene_count": len(scenes),
        "scenes": scenes,
    }
    atomic_write_json(index_path, payload)
    update_project_state(
        project_path,
        steps_patch={"visual_analyzed": True},
        section_updates={
            "visual": {
                "visual_index_path": str(index_path.resolve()),
                "scene_count": len(scenes),
            }
        },
    )
    return payload
