"""Gestion d'un LLM local autonome via llama-server.exe (sans Ollama)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

LOCAL_LLM_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    / "DeRushLab"
    / "local_llm"
)
DEFAULT_PORT = 8088

# Catalogue curé (Q4_K_M = meilleur ratio qualité / taille / vitesse)
LOCAL_MODELS: dict[str, dict] = {
    "llama-3.2-3b": {
        "label": "Llama 3.2 3B (Petit PC / CPU — ~2 Go)",
        "filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "min_ram_gb": 8,
        "min_vram_gb": 0,
        "size_gb": 2.0,
    },
    "qwen-2.5-7b": {
        "label": "Qwen 2.5 7B (Équilibré FR — ~4.7 Go)",
        "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "min_ram_gb": 16,
        "min_vram_gb": 6,
        "size_gb": 4.7,
    },
    "llama-3.1-8b": {
        "label": "Llama 3.1 8B (GPU 8-12 Go — ~4.9 Go)",
        "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "min_ram_gb": 16,
        "min_vram_gb": 8,
        "size_gb": 4.9,
    },
    "qwen-2.5-14b": {
        "label": "Qwen 2.5 14B (Gros PC / Qualité max — ~9 Go)",
        "filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "min_ram_gb": 32,
        "min_vram_gb": 12,
        "size_gb": 9.0,
    },
}


def recommend_local_model(hw_info: dict | None) -> str:
    """Choisit automatiquement la clé du meilleur modèle selon le scan matériel."""
    info = hw_info or {}
    ram_gb = float(info.get("ram_gb") or 0)
    gpus = info.get("gpus") or []
    best_vram_gb = max((float(g.get("vram_gb") or 0) for g in gpus), default=0.0)
    has_nvidia = bool(info.get("has_nvidia_gpu"))

    if has_nvidia and best_vram_gb >= 12 and ram_gb >= 32:
        return "qwen-2.5-14b"
    if has_nvidia and best_vram_gb >= 8 and ram_gb >= 16:
        return "llama-3.1-8b"
    if has_nvidia and best_vram_gb >= 6 and ram_gb >= 16:
        return "qwen-2.5-7b"
    return "llama-3.2-3b"


def get_model_path(model_key: str, base_dir: Path = LOCAL_LLM_DIR) -> Path:
    info = LOCAL_MODELS[model_key]
    return base_dir / "models" / info["filename"]


def resolve_llama_server_bin(app_dir: Path | None = None) -> Optional[Path]:
    """Localise ``llama-server.exe`` (dossier local_llm, dossier embarqué, ou PATH)."""
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    candidates: list[Path] = [LOCAL_LLM_DIR / exe_name]
    if app_dir is not None:
        candidates.extend(
            [
                app_dir / "llama" / exe_name,
                app_dir / "local_llm" / exe_name,
                app_dir / exe_name,
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which(exe_name)
    return Path(found) if found else None


def is_model_downloaded(model_key: str, base_dir: Path = LOCAL_LLM_DIR) -> bool:
    if model_key not in LOCAL_MODELS:
        return False
    dest = get_model_path(model_key, base_dir)
    return dest.is_file() and dest.stat().st_size > 100_000_000


def _pick_llama_release_asset(assets: list[dict], *, prefer_gpu: bool = True) -> tuple[str, str]:
    """Choisit le meilleur zip Windows x64 de ``ggml-org/llama.cpp`` (Vulkan GPU ou CPU)."""
    win_zips = [
        a
        for a in assets
        if str(a.get("name", "")).lower().endswith(".zip")
        and "win" in str(a.get("name", "")).lower()
        and "x64" in str(a.get("name", "")).lower()
        and a.get("browser_download_url")
    ]
    if not win_zips:
        raise RuntimeError("Aucun binaire Windows x64 trouvé dans la dernière release llama.cpp.")

    def _find_by(tokens: tuple[str, ...]) -> Optional[dict]:
        for asset in win_zips:
            low = str(asset.get("name", "")).lower()
            if all(tok in low for tok in tokens) and "cudart" not in low:
                return asset
        return None

    chosen = None
    if prefer_gpu:
        chosen = _find_by(("vulkan",)) or _find_by(("cuda", "12"))
    if chosen is None:
        chosen = _find_by(("cpu",)) or _find_by(("avx2",)) or win_zips[0]

    return str(chosen["name"]), str(chosen["browser_download_url"])


def download_llama_server(
    base_dir: Path = LOCAL_LLM_DIR,
    *,
    prefer_gpu: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Télécharge et extrait ``llama-server.exe`` (+ DLLs) depuis ``ggml-org/llama.cpp``."""
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    existing = base_dir / exe_name
    if existing.is_file():
        return existing

    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    req = urllib.request.Request(
        api_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "DeRushLab/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    if isinstance(releases, dict):
        releases = [releases]

    dl_url = ""
    last_err: Exception | None = None
    for rel in releases:
        try:
            _name, dl_url = _pick_llama_release_asset(
                list(rel.get("assets") or []), prefer_gpu=prefer_gpu
            )
            if dl_url:
                break
        except RuntimeError as exc:
            last_err = exc
            continue
    if not dl_url:
        raise last_err or RuntimeError("Aucun binaire Windows x64 trouvé dans les dernières releases llama.cpp.")
    base_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = base_dir / "llama_server_download.zip.part"
    try:
        dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "DeRushLab/1.0"})
        with urllib.request.urlopen(dl_req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            with tmp_zip.open("wb") as handle:
                while True:
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if progress_callback:
                        progress_callback(done, total)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname:
                    continue
                if fname.lower() == exe_name or fname.lower().endswith(".dll"):
                    out_file = base_dir / fname
                    with zf.open(member, "r") as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    if not existing.is_file():
        raise RuntimeError(f"Extraction terminée mais {exe_name} est introuvable dans l'archive.")
    return existing


def download_model(
    model_key: str,
    base_dir: Path = LOCAL_LLM_DIR,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Télécharge le fichier .gguf choisi avec suivi de progression."""
    info = LOCAL_MODELS[model_key]
    dest = get_model_path(model_key, base_dir)
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".gguf.part")
    req = urllib.request.Request(info["url"], headers={"User-Agent": "DeRushLab/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            with tmp.open("wb") as handle:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if progress_callback:
                        progress_callback(done, total)
        tmp.replace(dest)
        return dest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


class LocalLlamaServer:
    """Pilote llama-server.exe comme serveur OpenAI-compatible local."""

    def __init__(self, server_bin: Path, port: int = DEFAULT_PORT) -> None:
        self.server_bin = server_bin
        self.port = port
        self._proc: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, model_path: Path, *, ctx_size: int = 8192, gpu_layers: int = -1) -> str:
        if not self.server_bin.is_file():
            raise FileNotFoundError(f"llama-server introuvable : {self.server_bin}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Modèle GGUF introuvable : {model_path}")

        cmd = [
            str(self.server_bin),
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(ctx_size),
            "-ngl", str(gpu_layers),  # -1 = max GPU si CUDA dispo, 0 = CPU seul
        ]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        self._wait_ready(timeout_sec=30.0)
        return self.base_url

    def _wait_ready(self, timeout_sec: float) -> None:
        deadline = time.monotonic() + timeout_sec
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError("llama-server s'est arrêté de manière inattendue.")
            try:
                with urllib.request.urlopen(url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError("Démarrage de llama-server expiré.")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
