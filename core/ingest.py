"""Module d'ingestion média et de gestion d'état de projet.

Gère l'entrée vidéo depuis un fichier local ou une URL (via ``yt-dlp``),
extrait les métadonnées techniques via ``ffprobe`` et maintient un dossier
de projet isolé avec ``project_state.json`` pour permettre la reprise.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    yaml = None

DEFAULT_SUPPORTED_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".mxf")


class IngestError(RuntimeError):
    """Erreur levée lors de l'ingestion d'une source média."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Charge et valide le fichier de configuration YAML."""
    if yaml is None:
        raise ImportError("Le package 'PyYAML' est requis pour charger config.yaml.")
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration YAML invalide dans {path} (dictionnaire attendu).")
    return data


def _find_binary_in_dir(directory: Path, name: str) -> str | None:
    for candidate_name in (f"{name}.exe", name):
        candidate = directory / candidate_name
        if candidate.is_file():
            return str(candidate)
    return None


def _get_bundled_ffmpeg_dir() -> Path:
    """Retourne le dossier ``ffmpeg/`` embarqué à côté de l'application."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "ffmpeg"
    return Path(__file__).resolve().parents[1] / "ffmpeg"


def resolve_ffmpeg_binaries(config: dict[str, Any] | None = None) -> tuple[str, str]:
    """Résout ``ffmpeg`` et ``ffprobe`` (config.yaml, dossier embarqué ``ffmpeg/``, puis ``PATH``)."""
    raw_path = ""
    if config:
        raw_path = str(
            config.get("ffmpeg_path")
            or config.get("app", {}).get("ffmpeg_path")
            or ""
        ).strip()

    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None
    missing_configured: Path | None = None

    if raw_path:
        configured = Path(raw_path).expanduser()
        if configured.is_dir():
            ffmpeg_bin = _find_binary_in_dir(configured, "ffmpeg")
            ffprobe_bin = _find_binary_in_dir(configured, "ffprobe")
        elif configured.is_file():
            ffmpeg_bin = str(configured)
            ffprobe_bin = _find_binary_in_dir(configured.parent, "ffprobe")
        else:
            missing_configured = configured

    bundled_dir = _get_bundled_ffmpeg_dir()
    if bundled_dir.is_dir():
        ffmpeg_bin = ffmpeg_bin or _find_binary_in_dir(bundled_dir, "ffmpeg")
        ffprobe_bin = ffprobe_bin or _find_binary_in_dir(bundled_dir, "ffprobe")

    ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
    ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")

    if not ffmpeg_bin:
        hint = f" (chemin configuré introuvable : {missing_configured})" if missing_configured else ""
        raise FileNotFoundError(
            "Exécutable 'ffmpeg' introuvable"
            f"{hint}. Vérifiez le dossier 'ffmpeg/' embarqué, renseignez 'ffmpeg_path' dans config.yaml ou ajoutez-le au PATH."
        )
    if not ffprobe_bin:
        hint = f" (chemin configuré introuvable : {missing_configured})" if missing_configured else ""
        raise FileNotFoundError(
            "Exécutable 'ffprobe' introuvable"
            f"{hint}. Vérifiez le dossier 'ffmpeg/' embarqué, renseignez 'ffmpeg_path' dans config.yaml ou ajoutez-le au PATH."
        )
    return ffmpeg_bin, ffprobe_bin


def slugify_project_id(raw_name: str) -> str:
    """Normalise un identifiant de projet sûr pour le système de fichiers."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_name.strip()).strip("-_").lower()
    return slug or f"project-{int(datetime.now(timezone.utc).timestamp())}"


def get_project_state_path(project_dir: str | Path) -> Path:
    """Retourne le chemin vers ``project_state.json`` pour un dossier projet."""
    return Path(project_dir) / "project_state.json"


def atomic_write_json(target_path: str | Path, payload: dict[str, Any]) -> None:
    """Écrit un fichier JSON de manière atomique via un fichier temporaire."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(f"{target.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, target)


def load_project_state(project_dir: str | Path) -> dict[str, Any]:
    """Charge ``project_state.json`` ou retourne une structure vierge s'il n'existe pas."""
    project_path = Path(project_dir)
    state_path = get_project_state_path(project_path)
    if state_path.is_file():
        with state_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data

    now = _utc_now_iso()
    return {
        "project_id": project_path.name,
        "project_dir": str(project_path.resolve()),
        "created_at": now,
        "updated_at": now,
        "source": {},
        "steps": {
            "ingested": False,
            "audio_extracted": False,
            "transcribed": False,
        },
        "audio": {},
        "transcription": {},
    }


def update_project_state(
    project_dir: str | Path,
    *,
    steps_patch: dict[str, bool] | None = None,
    section_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Met à jour et persiste ``project_state.json``."""
    state = load_project_state(project_dir)
    state["updated_at"] = _utc_now_iso()
    if steps_patch:
        state.setdefault("steps", {}).update(steps_patch)
    if section_updates:
        for key, value in section_updates.items():
            state[key] = value
    atomic_write_json(get_project_state_path(project_dir), state)
    return state


def is_url(source: str | Path) -> bool:
    """Indique si la source fournie est une URL HTTP(S)."""
    if isinstance(source, Path):
        return False
    parsed = urlparse(str(source).strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or "/" not in rate_str:
        return None
    num_str, den_str = rate_str.split("/", 1)
    try:
        num = float(num_str)
        den = float(den_str)
        return round(num / den, 3) if den != 0 else None
    except ValueError:
        return None


def probe_media(media_path: str | Path, ffprobe_bin: str) -> dict[str, Any]:
    """Extrait la durée et les métadonnées techniques d'un fichier média via ``ffprobe``."""
    path = Path(media_path)
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise IngestError(f"Échec de ffprobe sur {path} : {proc.stderr.strip()}")

    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IngestError(f"Sortie ffprobe invalide pour {path} : {exc}") from exc

    fmt = raw.get("format", {})
    streams = raw.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_raw = fmt.get("duration") or (video_stream or {}).get("duration") or (audio_stream or {}).get("duration")
    duration_sec = round(float(duration_raw), 3) if duration_raw is not None else 0.0

    return {
        "duration_sec": duration_sec,
        "format_name": fmt.get("format_name"),
        "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
        "video": {
            "codec": video_stream.get("codec_name"),
            "width": video_stream.get("width"),
            "height": video_stream.get("height"),
            "fps": _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")),
        }
        if video_stream
        else None,
        "audio": {
            "codec": audio_stream.get("codec_name"),
            "sample_rate": int(audio_stream["sample_rate"]) if audio_stream.get("sample_rate") else None,
            "channels": audio_stream.get("channels"),
        }
        if audio_stream
        else None,
    }


def download_url(
    url: str,
    output_dir: str | Path,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Télécharge un flux vidéo/audio depuis une URL via ``yt-dlp``."""
    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Le package 'yt-dlp' est requis pour ingérer une URL.") from exc

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_files: list[Path] = []

    def _hook(status: dict[str, Any]) -> None:
        if status.get("status") == "finished" and status.get("filename"):
            downloaded_files.append(Path(status["filename"]))
        if progress_callback:
            total = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
            downloaded = status.get("downloaded_bytes") or 0
            percent = round((downloaded / total) * 100.0, 2) if total else None
            progress_callback(
                {
                    "status": status.get("status"),
                    "downloaded_bytes": downloaded,
                    "total_bytes": total,
                    "percent": percent,
                    "speed": status.get("speed"),
                    "eta": status.get("eta"),
                }
            )

    ydl_opts: dict[str, Any] = {
        "outtmpl": str(target_dir / "%(title).80s-%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            prepared = Path(ydl.prepare_filename(info))
    except Exception as exc:
        raise IngestError(f"Échec du téléchargement yt-dlp pour '{url}' : {exc}") from exc

    if prepared.is_file():
        return prepared
    mp4_candidate = prepared.with_suffix(".mp4")
    if mp4_candidate.is_file():
        return mp4_candidate
    for candidate in reversed(downloaded_files):
        if candidate.is_file():
            return candidate
    raise IngestError(f"Fichier téléchargé introuvable dans {target_dir} après yt-dlp.")


def _validate_local_file(file_path: Path, supported_extensions: tuple[str, ...]) -> int:
    if not file_path.is_file():
        raise FileNotFoundError(f"Fichier vidéo introuvable : {file_path}")
    size_bytes = file_path.stat().st_size
    if size_bytes <= 0:
        raise IngestError(f"Le fichier vidéo est vide : {file_path}")
    if supported_extensions and file_path.suffix.lower() not in supported_extensions:
        raise IngestError(
            f"Extension non supportée '{file_path.suffix}' (attendu : {', '.join(supported_extensions)})."
        )
    return size_bytes


def ingest_source(
    source: str | Path,
    config: dict[str, Any],
    *,
    project_id: str | None = None,
    projects_root: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ingère une source locale ou URL, crée le dossier projet et met à jour ``project_state.json``."""
    root = Path(projects_root or config.get("app", {}).get("work_dir", "./projects"))
    source_is_url = is_url(source)

    if project_id:
        resolved_id = slugify_project_id(project_id)
    elif source_is_url:
        parsed = urlparse(str(source))
        resolved_id = slugify_project_id(f"{parsed.netloc}-{parsed.path.rsplit('/', 1)[-1]}")
    else:
        resolved_id = slugify_project_id(Path(source).stem)

    project_dir = root / resolved_id
    project_dir.mkdir(parents=True, exist_ok=True)

    existing_state = load_project_state(project_dir)
    existing_media = existing_state.get("source", {}).get("media_path")
    if (
        not force
        and existing_state.get("steps", {}).get("ingested") is True
        and existing_media
        and Path(existing_media).is_file()
    ):
        return existing_state

    _, ffprobe_bin = resolve_ffmpeg_binaries(config)

    if source_is_url:
        media_path = download_url(str(source), project_dir / "source", progress_callback=progress_callback)
        size_bytes = media_path.stat().st_size
        source_type = "url"
        original_input = str(source)
    else:
        media_path = Path(source).expanduser().resolve()
        exts = tuple(
            ext.lower()
            for ext in config.get("ingest", {}).get("supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS)
        )
        size_bytes = _validate_local_file(media_path, exts)
        source_type = "local"
        original_input = str(media_path)

    metadata = probe_media(media_path, ffprobe_bin)

    source_info = {
        "type": source_type,
        "original_input": original_input,
        "media_path": str(media_path),
        "size_bytes": size_bytes,
        "duration_sec": metadata["duration_sec"],
        "metadata": metadata,
    }
    return update_project_state(
        project_dir,
        steps_patch={"ingested": True},
        section_updates={"source": source_info},
    )
