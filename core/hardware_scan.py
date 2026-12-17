"""Diagnostic matériel PC, recommandation de performances et installation à la demande.

Analyse CPU, RAM, GPU et disponibilité du runtime CUDA 12 sans alourdir
l'installeur de base, puis propose d'installer automatiquement les pilotes/DLL
nécessaires si un GPU NVIDIA compatible est détecté.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

CUDA_WHEEL_PACKAGES = (
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_total_ram_gb() -> float:
    """Retourne la RAM physique totale en Go."""
    if os.name == "nt":
        try:
            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                return round(mem.ullTotalPhys / (1024**3), 1)
        except Exception:
            pass
    return 0.0


def _query_nvidia_smi() -> list[dict[str, Any]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if not parts or not parts[0]:
                continue
            vram_gb = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 and parts[1].isdigit() else 0.0
            gpus.append({"name": parts[0], "vendor": "nvidia", "vram_gb": vram_gb})
        return gpus
    except Exception:
        return []


def _query_windows_gpus() -> list[dict[str, Any]]:
    if os.name != "nt":
        return []
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        raw = json.loads(proc.stdout)
        items = raw if isinstance(raw, list) else [raw]
        gpus: list[dict[str, Any]] = []
        for item in items:
            name = str(item.get("Name") or "").strip()
            if not name:
                continue
            lower = name.lower()
            if "nvidia" in lower or "geforce" in lower or "rtx" in lower or "gtx" in lower:
                vendor = "nvidia"
            elif "amd" in lower or "radeon" in lower:
                vendor = "amd"
            elif "intel" in lower:
                vendor = "intel"
            else:
                vendor = "other"
            ram_bytes = int(item.get("AdapterRAM") or 0)
            vram_gb = round(ram_bytes / (1024**3), 1) if ram_bytes > 0 else 0.0
            gpus.append({"name": name, "vendor": vendor, "vram_gb": vram_gb})
        return gpus
    except Exception:
        return []


def is_cuda12_runtime_ready(extra_dirs: list[Path] | None = None) -> bool:
    """Vérifie si ``cublas64_12.dll`` est disponible et chargeable."""
    for folder in extra_dirs or []:
        if (folder / "cublas64_12.dll").is_file():
            return True
    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        return False


def register_cuda_directory(cuda_dir: str | Path) -> None:
    """Ajoute un dossier de DLL CUDA 12 au processus courant."""
    path = Path(cuda_dir)
    if not path.is_dir():
        return
    path_str = str(path)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(path_str)
    if path_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = path_str + os.pathsep + os.environ.get("PATH", "")


def recommend_settings(
    *,
    cpu_cores: int,
    ram_gb: float,
    gpus: list[dict[str, Any]],
    has_nvidia_driver: bool,
    cuda_12_ready: bool,
) -> dict[str, Any]:
    """Calcule la configuration optimale Whisper pour le PC détecté."""
    nvidia_gpus = [g for g in gpus if g.get("vendor") == "nvidia"]
    has_nvidia = bool(nvidia_gpus)
    max_vram = max((float(g.get("vram_gb", 0.0)) for g in nvidia_gpus), default=0.0)

    if has_nvidia and has_nvidia_driver and cuda_12_ready:
        if max_vram >= 8.0 or max_vram == 0.0:
            model = "large-v3-turbo"
        elif max_vram >= 5.0:
            model = "medium"
        else:
            model = "small"
        return {
            "recommended_model": model,
            "recommended_device": "cuda",
            "recommended_compute_type": "float16",
            "needs_cuda_install": False,
            "needs_driver_install": False,
            "summary": (
                f"Accélération GPU CUDA 12 active ({nvidia_gpus[0]['name']}) — "
                f"modèle recommandé : '{model}' (vitesse maximale ~10×)."
            ),
        }

    if has_nvidia and has_nvidia_driver and not cuda_12_ready:
        cpu_model = "small" if cpu_cores <= 8 else "medium"
        return {
            "recommended_model": cpu_model,
            "recommended_device": "cpu",
            "recommended_compute_type": "int8",
            "needs_cuda_install": True,
            "needs_driver_install": False,
            "summary": (
                f"GPU NVIDIA détecté ({nvidia_gpus[0]['name']}), mais CUDA 12 est absent. "
                "Installez l'accélération GPU en 1 clic pour passer en 'large-v3-turbo' (~10× plus rapide)."
            ),
        }

    if has_nvidia and not has_nvidia_driver:
        return {
            "recommended_model": "small",
            "recommended_device": "cpu",
            "recommended_compute_type": "int8",
            "needs_cuda_install": True,
            "needs_driver_install": True,
            "summary": (
                f"GPU NVIDIA détecté ({nvidia_gpus[0]['name']}), mais le pilote NVIDIA / nvidia-smi est absent. "
                "Installez le pilote NVIDIA + CUDA 12 pour débloquer l'accélération GPU."
            ),
        }

    # PC sans GPU NVIDIA (CPU uniquement)
    if cpu_cores >= 16 and ram_gb >= 16.0:
        model = "medium"
    elif cpu_cores >= 8 and ram_gb >= 8.0:
        model = "small"
    else:
        model = "base"

    return {
        "recommended_model": model,
        "recommended_device": "cpu",
        "recommended_compute_type": "int8",
        "needs_cuda_install": False,
        "needs_driver_install": False,
        "summary": (
            f"Mode CPU optimisé ({cpu_cores} threads, {ram_gb} Go RAM) — "
            f"modèle recommandé : '{model}'."
        ),
    }


def scan_hardware(extra_cuda_dirs: list[Path] | None = None) -> dict[str, Any]:
    """Effectue un scan complet des composants du PC et retourne les recommandations."""
    cpu_cores = os.cpu_count() or 4
    cpu_name = platform.processor() or platform.machine() or "CPU"
    ram_gb = get_total_ram_gb()

    smi_gpus = _query_nvidia_smi()
    has_nvidia_driver = bool(smi_gpus)
    gpus = smi_gpus if smi_gpus else _query_windows_gpus()
    cuda_ready = is_cuda12_runtime_ready(extra_cuda_dirs)

    rec = recommend_settings(
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        gpus=gpus,
        has_nvidia_driver=has_nvidia_driver,
        cuda_12_ready=cuda_ready,
    )
    return {
        "cpu_name": cpu_name,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "gpus": gpus,
        "has_nvidia_gpu": any(g.get("vendor") == "nvidia" for g in gpus),
        "has_nvidia_driver": has_nvidia_driver,
        "cuda_12_ready": cuda_ready,
        **rec,
    }


def _find_win64_wheel_url(package_name: str, timeout_sec: int = 20) -> tuple[str, str]:
    url = f"https://pypi.org/pypi/{package_name}/json"
    req = urllib.request.Request(url, headers={"User-Agent": "DeRushLab-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidate_lists = [data.get("urls", [])] + list(reversed(list(data.get("releases", {}).values())))
    for files in candidate_lists:
        for file_info in files:
            fname = str(file_info.get("filename", ""))
            if (
                file_info.get("packagetype") == "bdist_wheel"
                and "win_amd64" in fname
                and not file_info.get("yanked", False)
            ):
                return fname, str(file_info["url"])
    raise RuntimeError(f"Aucune wheel win_amd64 trouvée sur PyPI pour {package_name}.")


def install_cuda_runtime_dlls(
    target_dir: str | Path,
    *,
    progress_callback: Callable[[int, str], None] | None = None,
) -> list[Path]:
    """Télécharge les DLL CUDA 12 officielles depuis PyPI et les installe dans ``target_dir``."""
    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extracted_dlls: list[Path] = []
    total_pkgs = len(CUDA_WHEEL_PACKAGES)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for pkg_idx, pkg_name in enumerate(CUDA_WHEEL_PACKAGES, start=1):
            base_pct = int(((pkg_idx - 1) / total_pkgs) * 100)
            if progress_callback:
                progress_callback(base_pct, f"Recherche de {pkg_name} sur PyPI...")
            fname, wheel_url = _find_win64_wheel_url(pkg_name)
            wheel_path = tmp_path / fname

            req = urllib.request.Request(wheel_url, headers={"User-Agent": "DeRushLab-Setup/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                total_bytes = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with wheel_path.open("wb") as out_f:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback and total_bytes > 0:
                            pkg_pct = downloaded / total_bytes
                            global_pct = min(98, int(((pkg_idx - 1 + pkg_pct * 0.85) / total_pkgs) * 100))
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total_bytes / (1024 * 1024)
                            progress_callback(
                                global_pct,
                                f"Téléchargement {pkg_name} : {mb_done:.0f} / {mb_tot:.0f} Mo",
                            )

            if progress_callback:
                progress_callback(
                    min(99, int(((pkg_idx - 0.1) / total_pkgs) * 100)),
                    f"Extraction des DLL de {pkg_name}...",
                )
            with zipfile.ZipFile(wheel_path, "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".dll"):
                        dll_name = Path(member).name
                        out_dll = dest / dll_name
                        with zf.open(member) as src_f, out_dll.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        extracted_dlls.append(out_dll)

    register_cuda_directory(dest)
    if progress_callback:
        progress_callback(100, f"Accélération GPU CUDA 12 installée ({len(extracted_dlls)} DLL).")
    return extracted_dlls
