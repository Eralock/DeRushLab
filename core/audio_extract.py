"""Module d'extraction audio et de détection des silences.

Extrait une piste WAV mono 16 kHz (``audio_16k_mono.wav``) via ``ffmpeg``,
détecte les zones de silence avec le filtre ``silencedetect`` et calcule
les segments actifs ``(start_sec, end_sec)`` dans le dossier du projet.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from core.ingest import (
    atomic_write_json,
    load_project_state,
    probe_media,
    resolve_ffmpeg_binaries,
    update_project_state,
)

AUDIO_FILENAME = "audio_16k_mono.wav"
AUDIO_ANALYSIS_FILENAME = "audio_analysis.json"

_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\|\s*silence_duration:\s*(-?[0-9]+(?:\.[0-9]+)?)"
)
_FFMPEG_TIME_RE = re.compile(r"time=(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)")


def _parse_ffmpeg_time_sec(line: str) -> float | None:
    match = _FFMPEG_TIME_RE.search(line)
    if not match:
        return None
    h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return h * 3600.0 + m * 60.0 + s


def _run_ffmpeg_with_progress(
    cmd: list[str],
    *,
    phase: str,
    total_duration_sec: float,
    progress_callback: Callable[[dict[str, Any]], None],
) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr_lines: list[str] = []
    last_pct = -5.0
    assert proc.stderr is not None
    for line in proc.stderr:
        stderr_lines.append(line)
        cur_sec = _parse_ffmpeg_time_sec(line)
        if cur_sec is not None and total_duration_sec > 0:
            pct = min(100.0, round((cur_sec / total_duration_sec) * 100.0, 1))
            if pct - last_pct >= 2.0 or pct >= 100.0:
                last_pct = pct
                progress_callback(
                    {
                        "phase": phase,
                        "current_sec": round(cur_sec, 1),
                        "total_sec": round(total_duration_sec, 1),
                        "percent": pct,
                    }
                )
    proc.wait()
    return proc.returncode, "".join(stderr_lines)


class AudioExtractError(RuntimeError):
    """Erreur levée lors de l'extraction ou l'analyse audio."""


def extract_mono_wav(
    media_path: str | Path,
    output_wav_path: str | Path,
    ffmpeg_bin: str,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    total_duration_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Extrait la piste audio en WAV PCM 16-bit mono 16 kHz via ``ffmpeg``."""
    src = Path(media_path)
    if not src.is_file():
        raise FileNotFoundError(f"Fichier média introuvable pour extraction audio : {src}")

    dst = Path(output_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        str(dst),
    ]
    if progress_callback is not None:
        returncode, stderr_txt = _run_ffmpeg_with_progress(
            cmd,
            phase="extract_wav",
            total_duration_sec=total_duration_sec,
            progress_callback=progress_callback,
        )
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        returncode, stderr_txt = proc.returncode, proc.stderr

    if returncode != 0:
        raise AudioExtractError(f"Échec de l'extraction audio ffmpeg : {stderr_txt.strip()}")
    if not dst.is_file() or dst.stat().st_size <= 0:
        raise AudioExtractError(f"Fichier audio extrait absent ou vide : {dst}")
    return dst


def parse_silencedetect_output(
    stderr_text: str,
    total_duration_sec: float,
) -> tuple[list[dict[str, float]], list[tuple[float, float]]]:
    """Parse la sortie ``silencedetect`` de FFmpeg et calcule les segments actifs."""
    silences: list[dict[str, float]] = []
    pending_start: float | None = None

    for line in stderr_text.splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            pending_start = max(0.0, float(start_match.group(1)))
            continue

        end_match = _SILENCE_END_RE.search(line)
        if end_match:
            end_val = max(0.0, float(end_match.group(1)))
            dur_val = max(0.0, float(end_match.group(2)))
            start_val = pending_start if pending_start is not None else max(0.0, end_val - dur_val)
            silences.append(
                {
                    "start_sec": round(start_val, 3),
                    "end_sec": round(end_val, 3),
                    "duration_sec": round(max(0.0, end_val - start_val), 3),
                }
            )
            pending_start = None

    if pending_start is not None and total_duration_sec > pending_start:
        silences.append(
            {
                "start_sec": round(pending_start, 3),
                "end_sec": round(total_duration_sec, 3),
                "duration_sec": round(total_duration_sec - pending_start, 3),
            }
        )

    silences.sort(key=lambda item: item["start_sec"])

    speech_segments: list[tuple[float, float]] = []
    cursor = 0.0
    for silence in silences:
        s_start = silence["start_sec"]
        s_end = silence["end_sec"]
        if s_start - cursor > 1e-3:
            speech_segments.append((round(cursor, 3), round(s_start, 3)))
        cursor = max(cursor, s_end)

    if total_duration_sec - cursor > 1e-3:
        speech_segments.append((round(cursor, 3), round(total_duration_sec, 3)))

    return silences, speech_segments


def detect_silences(
    audio_path: str | Path,
    ffmpeg_bin: str,
    total_duration_sec: float,
    *,
    noise_db: float = -35.0,
    min_duration_sec: float = 1.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, float]], list[tuple[float, float]]]:
    """Exécute le filtre ``silencedetect`` sur ``audio_path`` et retourne silences et segments actifs."""
    src = Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"Fichier audio introuvable pour détection de silences : {src}")

    filter_arg = f"silencedetect=noise={noise_db}dB:d={min_duration_sec}"
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(src),
        "-af",
        filter_arg,
        "-f",
        "null",
        "-",
    ]
    if progress_callback is not None:
        returncode, stderr_txt = _run_ffmpeg_with_progress(
            cmd,
            phase="silencedetect",
            total_duration_sec=total_duration_sec,
            progress_callback=progress_callback,
        )
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        returncode, stderr_txt = proc.returncode, proc.stderr

    if returncode != 0:
        raise AudioExtractError(f"Échec de silencedetect ffmpeg : {stderr_txt.strip()}")

    return parse_silencedetect_output(stderr_txt, total_duration_sec)


def filter_speech_segments(
    silences: list[dict[str, float]],
    total_duration_sec: float,
    *,
    min_silence_sec: float = 1.0,
) -> tuple[list[dict[str, float]], list[tuple[float, float]]]:
    """Recalcule les zones de silence et segments actifs pour un seuil ``min_silence_sec``."""
    filtered_silences = [
        s
        for s in sorted(silences, key=lambda item: float(item["start_sec"]))
        if float(s.get("duration_sec", float(s["end_sec"]) - float(s["start_sec"]))) >= min_silence_sec
    ]
    speech_segments: list[tuple[float, float]] = []
    cursor = 0.0
    for silence in filtered_silences:
        s_start = float(silence["start_sec"])
        s_end = float(silence["end_sec"])
        if s_start - cursor > 1e-3:
            speech_segments.append((round(cursor, 3), round(s_start, 3)))
        cursor = max(cursor, s_end)
    if total_duration_sec - cursor > 1e-3:
        speech_segments.append((round(cursor, 3), round(total_duration_sec, 3)))
    return filtered_silences, speech_segments


def extract_and_analyze_audio(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    force: bool = False,
    detect_silences_enabled: bool | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Extrait ``audio_16k_mono.wav``, détecte optionnellement les silences et met à jour l'état."""
    project_path = Path(project_dir)
    state = load_project_state(project_path)

    analysis_path = project_path / AUDIO_ANALYSIS_FILENAME
    audio_wav_path = project_path / AUDIO_FILENAME
    if (
        not force
        and state.get("steps", {}).get("audio_extracted") is True
        and audio_wav_path.is_file()
        and analysis_path.is_file()
    ):
        with analysis_path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        cached["speech_segments"] = [
            (float(seg[0]), float(seg[1])) for seg in cached.get("speech_segments", [])
        ]
        return cached

    media_path = state.get("source", {}).get("media_path")
    if not media_path:
        raise AudioExtractError(
            f"Aucune source ingérée trouvée dans {project_path / 'project_state.json'}."
        )

    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg_binaries(config)
    audio_cfg = config.get("audio", {})
    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    channels = int(audio_cfg.get("channels", 1))
    noise_db = float(audio_cfg.get("silence_noise_db", -35.0))
    min_silence_sec = float(audio_cfg.get("silence_min_duration_sec", 1.5))
    run_silence_detect = (
        bool(detect_silences_enabled)
        if detect_silences_enabled is not None
        else bool(audio_cfg.get("detect_silences_enabled", True))
    )

    source_duration = float(state.get("source", {}).get("duration_sec") or 0.0)
    extract_mono_wav(
        media_path,
        audio_wav_path,
        ffmpeg_bin,
        sample_rate=sample_rate,
        channels=channels,
        total_duration_sec=source_duration,
        progress_callback=progress_callback,
    )

    audio_meta = probe_media(audio_wav_path, ffprobe_bin)
    duration_sec = float(audio_meta.get("duration_sec") or source_duration or 0.0)

    if run_silence_detect:
        silences, speech_segments = detect_silences(
            audio_wav_path,
            ffmpeg_bin,
            duration_sec,
            noise_db=noise_db,
            min_duration_sec=min_silence_sec,
            progress_callback=progress_callback,
        )
    else:
        silences = []
        speech_segments = [(0.0, round(duration_sec, 3))] if duration_sec > 0 else []

    result: dict[str, Any] = {
        "audio_path": str(audio_wav_path.resolve()),
        "duration_sec": duration_sec,
        "sample_rate": sample_rate,
        "channels": channels,
        "detect_silences_enabled": run_silence_detect,
        "silence_noise_db": noise_db,
        "silence_min_duration_sec": min_silence_sec,
        "silences": silences,
        "speech_segments": speech_segments,
    }

    serializable_result = {
        **result,
        "speech_segments": [[s, e] for s, e in speech_segments],
    }
    atomic_write_json(analysis_path, serializable_result)

    update_project_state(
        project_path,
        steps_patch={"audio_extracted": True},
        section_updates={
            "audio": {
                "audio_path": result["audio_path"],
                "analysis_path": str(analysis_path.resolve()),
                "duration_sec": duration_sec,
                "silence_count": len(silences),
                "speech_segment_count": len(speech_segments),
            }
        },
    )
    return result
