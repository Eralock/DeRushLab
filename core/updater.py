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


RELEASE_CHANGELOG: dict[str, list[str]] = {
    "0.2.16": [
        "Installation automatique en 1 clic de llama-server.exe (+ DLLs) depuis les releases officielles ggml-org/llama.cpp (Vulkan GPU ou CPU).",
        "Correction de la détection des releases llama.cpp (releases?per_page=10).",
        "5 thèmes visuels sélectionnables en direct depuis Crédits : Studio NLE, Émeraude, Ambre Studio, Néon Violet et Clair Moderne.",
    ],
    "0.2.15": [
        "Ajout du mode IA Locale autonome (sans clé API, sans Ollama) via llama-server.exe avec recommandation automatique selon le PC.",
        "Téléchargement intégré des modèles GGUF (Llama 3.2 3B, Qwen 2.5 7B, Llama 3.1 8B, Qwen 2.5 14B) avec progression en direct.",
        "Optimisation des appels API (lots doublés à 240 segments + pause automatique entre lots pour éviter HTTP 429).",
    ],
    "0.2.14": [
        "Nouveau mode par défaut « Dérush Propre (silences + répétitions) » pour les vidéos parlées (face-cam, interview, tuto, YouTube).",
        "Détection et suppression automatique des hésitations, faux départs et répétitions en conservant la dernière prise complète.",
        "Export direct en .edl / .xml / .md / .json sans avoir à configurer un fil rouge complexe (le bouton Fil Rouge reste disponible en mode avancé).",
    ],
    "0.2.13": [
        "Ajout d'une barre de progression et d'un pourcentage en direct pendant la génération du squelette (lot i/N).",
        "Affichage du pourcentage aussi sur le bouton de génération et dans le badge Squelette de la barre latérale.",
    ],
    "0.2.12": [
        "Liste des modèles Gemini filtrée strictement sur les 3 meilleurs modèles texte stables (gemini-2.5-flash, gemini-2.5-flash-lite, gemini-2.5-pro).",
        "Correction des timeouts LLM : prompt allégé (~3x plus rapide), timeout porté à 120s et nouvelle tentative automatique.",
        "Message clair en cas de délai dépassé conseillant gemini-2.5-flash-lite ou Groq (llama-3.3-70b-versatile).",
    ],
    "0.2.11": [
        "Ajout du support des IA narratives gratuites (Google Gemini, Groq) + OpenAI dans l'onglet 3 (Fil Rouge).",
        "Menu déroulant « Modèle » éditable rempli automatiquement selon les modèles accessibles par votre clé API (avec bouton Rafraîchir).",
        "Clé API sauvegardée localement (user_prefs.json) avec bouton « Clé gratuite » et indicateur d'état en direct.",
        "Prompt narratif renforcé : rejette les passages plats/répétitifs et privilégie des séquences continues cohérentes.",
    ],
    "0.2.10": [
        "Onglet 3 (Fil Rouge) : la colonne « Part durée (%) » est remplacée par « Durée (min) » avec conversion automatique.",
        "Saisie directe des minutes par étape (virgule ou point acceptés), la durée cible totale s'adapte automatiquement.",
    ],
    "0.2.9": [
        "Correction du lien audio XML dans Premiere Pro / DaVinci Resolve pour les rushs multi-canaux (ex. OBS 6 canaux, 5.1, etc.).",
        "Détection automatique via ffprobe du nombre réel de canaux audio, du nombre de pistes, du taux d'échantillonnage et de la résolution (sans limite de pistes).",
    ],
    "0.2.8": [
        "Dossier d'export par défaut déplacé vers Documents\\DeRushLab\\exports (plus visible que le dossier d'installation).",
        "Vérification automatique que chaque fichier exporté existe et n'est pas vide avant d'afficher « Export terminé ».",
        "Ajout du bouton « Ouvrir le dossier » dans la popup de fin d'export et à côté des boutons d'export.",
        "Nettoyage interne des workers en arrière-plan.",
    ],
    "0.2.7": [
        "Message automatique « Mise à jour réussie » affiché après chaque mise à jour avec la liste des ajouts et correctifs.",
        "Ajout de 3 tailles de police dans la barre latérale (Petite / Normale / Grande), mémorisées entre les sessions.",
        "Un seul installateur complet (DeRushLab_Setup_vX.Y.Z.exe) désormais utilisé aussi pour la mise à jour auto GitHub.",
    ],
    "0.2.6": [
        "Correction de l'export XML (<xmeml version=\"4\"> complet avec piste audio, <rate> et fichiers dédupliqués).",
        "Support multi-rushs dans l'étape Squelette (toutes les vidéos analysées sont combinées ensemble).",
    ],
    "0.2.5": [
        "Correction du chemin ffmpeg_path : détection automatique du dossier ffmpeg/ embarqué et repli sur PATH.",
    ],
    "0.2.4": [
        "Ajout du bouton de mise à jour automatique depuis GitHub dans la fenêtre Crédits.",
    ],
}


def get_user_prefs_path() -> Path:
    """Retourne le chemin du fichier de préférences utilisateur persistant entre les mises à jour."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "DeRushLab" / "user_prefs.json"


def load_user_prefs(prefs_path: Optional[Path] = None) -> dict:
    """Charge les préférences utilisateur (retourne un dict vide si absent ou invalide)."""
    path = prefs_path or get_user_prefs_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_user_prefs(prefs: dict, prefs_path: Optional[Path] = None) -> Path:
    """Enregistre les préférences utilisateur de manière atomique."""
    path = prefs_path or get_user_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(prefs, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)
    return path


def get_changelog_for_version(version: str, custom_notes: str = "") -> str:
    """Retourne le texte des nouveautés / correctifs pour ``version``."""
    cleaned_notes = (custom_notes or "").strip()
    if cleaned_notes:
        return cleaned_notes
    clean_ver = (version or "").strip().lstrip("vV")
    items = RELEASE_CHANGELOG.get(clean_ver)
    if items:
        return "\n".join(f"• {item}" for item in items)
    return f"• DeRushLab a été mis à jour vers la version v{clean_ver}."
