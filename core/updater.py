"""Vérification et téléchargement automatique des mises à jour depuis GitHub Releases."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

GITHUB_REPO = "Eralock/DeRushLab"
GITHUB_API_LATEST = "https://api.github.com/repos/{repo}/releases/latest"
USER_AGENT = "DeRushLab-Updater/1.0"


@dataclass(frozen=True)
class ReleaseInfo:
    """Informations sur la dernière release GitHub disponible."""

    tag_name: str
    version: str
    name: str
    notes: str
    html_url: str
    asset_name: Optional[str]
    asset_url: Optional[str]
    asset_size: int
    update_available: bool


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Convertit une chaîne de version (ex. 'v0.2.3') en tuple d'entiers comparable."""
    cleaned = (version_str or "").strip().lstrip("vV")
    if not cleaned:
        return (0,)
    parts: list[int] = []
    for chunk in cleaned.split("."):
        match = re.match(r"^(\d+)", chunk.strip())
        if match:
            parts.append(int(match.group(1)))
        else:
            parts.append(0)
    return tuple(parts) or (0,)


def is_newer_version(latest_version: str, current_version: str) -> bool:
    """Retourne True si ``latest_version`` est strictement supérieure à ``current_version``."""
    latest_parts = list(parse_version_tuple(latest_version))
    current_parts = list(parse_version_tuple(current_version))
    max_len = max(len(latest_parts), len(current_parts))
    latest_parts.extend([0] * (max_len - len(latest_parts)))
    current_parts.extend([0] * (max_len - len(current_parts)))
    return tuple(latest_parts) > tuple(current_parts)


def select_installer_asset(assets: list[dict]) -> tuple[Optional[str], Optional[str], int]:
    """Sélectionne le meilleur asset ``.exe`` d'une release GitHub."""
    exe_assets = [
        asset
        for asset in assets
        if str(asset.get("name", "")).lower().endswith(".exe")
        and asset.get("browser_download_url")
    ]
    if not exe_assets:
        return None, None, 0

    preferred = next(
        (
            asset
            for asset in exe_assets
            if "update" in str(asset.get("name", "")).lower()
        ),
        exe_assets[0],
    )
    return (
        str(preferred.get("name", "")),
        str(preferred.get("browser_download_url", "")),
        int(preferred.get("size") or 0),
    )


def check_latest_release(
    current_version: str,
    repo: str = GITHUB_REPO,
    timeout_sec: float = 15.0,
) -> ReleaseInfo:
    """Interroge l'API GitHub Releases et compare avec ``current_version``."""
    url = GITHUB_API_LATEST.format(repo=repo)
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"Aucune release publiée trouvée sur GitHub ({repo})."
            ) from exc
        raise RuntimeError(f"Erreur GitHub HTTP {exc.code} : {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Impossible de contacter GitHub ({exc.reason})."
        ) from exc

    tag_name = str(payload.get("tag_name") or "").strip()
    version = tag_name.lstrip("vV") or str(payload.get("name") or "").strip()
    asset_name, asset_url, asset_size = select_installer_asset(
        list(payload.get("assets") or [])
    )

    return ReleaseInfo(
        tag_name=tag_name or f"v{version}",
        version=version,
        name=str(payload.get("name") or tag_name or version),
        notes=str(payload.get("body") or ""),
        html_url=str(payload.get("html_url") or f"https://github.com/{repo}/releases"),
        asset_name=asset_name,
        asset_url=asset_url,
        asset_size=asset_size,
        update_available=is_newer_version(version, current_version),
    )


def download_update_installer(
    url: str,
    filename: str,
    dest_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_sec: float = 30.0,
) -> Path:
    """Télécharge l'installateur ``.exe`` avec suivi de progression et annulation."""
    target_dir = dest_dir or (Path(tempfile.gettempdir()) / "DeRushLab_updates")
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name or "DeRushLab_Update.exe"
    dest_path = target_dir / safe_name
    tmp_path = target_dir / f"{safe_name}.part"

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            total_bytes = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_path.open("wb") as handle:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Téléchargement annulé par l'utilisateur.")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        progress_callback(downloaded, total_bytes)
        tmp_path.replace(dest_path)
        return dest_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def launch_installer(installer_path: Path) -> None:
    """Lance l'installateur de mise à jour téléchargé."""
    path_str = str(installer_path)
    if sys.platform == "win32":
        os.startfile(path_str)  # noqa: S606
    else:
        subprocess.Popen([path_str])
