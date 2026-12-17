"""Module de transcription audio horodatée via ``faster-whisper``.

Produit ``transcript_index.json`` dans le dossier du projet avec sauvegarde
incrémentale, reprise sur fichier existant valide et mise à jour de
``project_state.json``.
"""

from __future__ import annotations

import inspect
import json
import os
import time
import wave
from pathlib import Path
from typing import Any, Callable

from core.audio_extract import AUDIO_FILENAME
from core.ingest import atomic_write_json, load_project_state, update_project_state

TRANSCRIPT_INDEX_FILENAME = "transcript_index.json"


class TranscriptionError(RuntimeError):
    """Erreur levée lors de la transcription audio."""


def format_timecode(seconds: float) -> str:
    """Formate une durée en secondes au format ``HH:MM:SS.ms``."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def load_valid_transcript_index(index_path: str | Path) -> dict[str, Any] | None:
    """Charge ``transcript_index.json`` s'il existe, est complet et structurellement valide."""
    path = Path(index_path)
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict) or data.get("completed") is not True:
        return None
    segments = data.get("segments")
    if not isinstance(segments, list):
        return None

    required_keys = {"segment_id", "start_sec", "end_sec", "start_tc", "end_tc", "text"}
    if any(not isinstance(seg, dict) or not required_keys.issubset(seg.keys()) for seg in segments):
        return None
    return data


def _build_index_payload(
    *,
    audio_path: Path,
    model_size: str,
    language: str | None,
    segments: list[dict[str, Any]],
    completed: bool,
) -> dict[str, Any]:
    return {
        "audio_path": str(audio_path.resolve()),
        "model_size": model_size,
        "language": language,
        "completed": completed,
        "segment_count": len(segments),
        "segments": segments,
    }


def _load_wav_as_float32(wav_path: Path) -> Any:
    """Charge un fichier WAV PCM 16-bit en tableau float32 normalisé [-1, 1]."""
    import numpy as np  # type: ignore[import-not-found]

    with wave.open(str(wav_path), "rb") as wf:
        raw_bytes = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    del raw_bytes
    samples /= 32768.0
    return samples


def assign_speakers_to_segments(
    segments: list[dict[str, Any]],
    audio_samples: Any = None,
    *,
    sample_rate: int = 16000,
    max_speakers: int = 4,
) -> list[dict[str, Any]]:
    """Attribue un label ``speaker`` (Intervenant 1..N) par clustering acoustique léger."""
    if not segments:
        return segments

    has_array = audio_samples is not None and hasattr(audio_samples, "__len__") and not isinstance(audio_samples, str)
    if not has_array:
        speaker_idx = 1
        prev_end = 0.0
        for seg in segments:
            gap = float(seg["start_sec"]) - prev_end
            if prev_end > 0 and gap >= 1.8 and max_speakers > 1:
                speaker_idx = 2 if speaker_idx == 1 else 1
            seg["speaker"] = f"Intervenant {speaker_idx}"
            prev_end = float(seg["end_sec"])
        return segments

    import numpy as np  # type: ignore[import-not-found]

    total_samples = len(audio_samples)
    features: list[tuple[float, float] | None] = []
    for seg in segments:
        i0 = max(0, int(float(seg["start_sec"]) * sample_rate))
        i1 = min(total_samples, int(float(seg["end_sec"]) * sample_rate))
        chunk = audio_samples[i0:i1]
        if len(chunk) < 160:
            features.append(None)
            continue
        rms = float(np.sqrt(np.mean(chunk * chunk))) + 1e-6
        zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk)))))
        features.append((zcr * 10.0, float(np.log10(rms))))

    centroids: list[tuple[float, float]] = []
    counts: list[int] = []
    last_cluster = 0
    prev_end = 0.0

    for seg, feat in zip(segments, features):
        gap = float(seg["start_sec"]) - prev_end
        prev_end = float(seg["end_sec"])
        if feat is None:
            seg["speaker"] = f"Intervenant {last_cluster + 1}"
            continue

        if not centroids:
            centroids.append(feat)
            counts.append(1)
            last_cluster = 0
            seg["speaker"] = "Intervenant 1"
            continue

        dists = [
            ((feat[0] - c[0]) ** 2 + (feat[1] - c[1]) ** 2) ** 0.5
            for c in centroids
        ]
        best_idx = min(range(len(dists)), key=lambda i: dists[i])
        if dists[best_idx] > 0.55 and gap >= 0.35 and len(centroids) < max_speakers:
            centroids.append(feat)
            counts.append(1)
            best_idx = len(centroids) - 1
        else:
            n = counts[best_idx]
            c = centroids[best_idx]
            centroids[best_idx] = (
                (c[0] * n + feat[0]) / (n + 1),
                (c[1] * n + feat[1]) / (n + 1),
            )
            counts[best_idx] = n + 1

        last_cluster = best_idx
        seg["speaker"] = f"Intervenant {best_idx + 1}"

    return segments


def transcribe_project(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    force: bool = False,
    save_every_n: int = 25,
    diarization: bool | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
    pause_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Transcrit la piste audio du projet et enregistre ``transcript_index.json``."""
    project_path = Path(project_dir)
    state = load_project_state(project_path)
    index_path = project_path / TRANSCRIPT_INDEX_FILENAME

    if not force:
        cached = load_valid_transcript_index(index_path)
        if cached is not None:
            if not state.get("steps", {}).get("transcribed"):
                update_project_state(
                    project_path,
                    steps_patch={"transcribed": True},
                    section_updates={
                        "transcription": {
                            "transcript_index_path": str(index_path.resolve()),
                            "segment_count": cached["segment_count"],
                            "language": cached.get("language"),
                            "model_size": cached.get("model_size"),
                        }
                    },
                )
            return cached

    audio_path_str = state.get("audio", {}).get("audio_path") or str(project_path / AUDIO_FILENAME)
    audio_path = Path(audio_path_str)
    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Piste audio introuvable pour la transcription : {audio_path}. "
            "Exécutez d'abord l'extraction audio."
        )

    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Le package 'faster-whisper' est requis pour la transcription."
        ) from exc

    t_cfg = config.get("transcription", {})
    model_size = str(t_cfg.get("model_size", "medium"))
    device = str(t_cfg.get("device", "auto"))
    compute_type = str(t_cfg.get("compute_type", "auto"))
    language = t_cfg.get("language") or None
    vad_filter = bool(t_cfg.get("vad_filter", False))
    diarization_enabled = (
        bool(diarization)
        if diarization is not None
        else bool(t_cfg.get("diarization_enabled", False))
    )
    chunk_length_sec = int(t_cfg.get("chunk_length_sec", 30))
    cpu_threads = int(t_cfg.get("cpu_threads") or max(4, min(16, (os.cpu_count() or 4) - 2)))
    beam_size = int(t_cfg.get("beam_size", 3))

    audio_input: Any = str(audio_path)
    if audio_path.suffix.lower() == ".wav":
        try:
            audio_input = _load_wav_as_float32(audio_path)
        except (wave.Error, ImportError):
            audio_input = str(audio_path)

    def _run_whisper(target_device: str, target_compute: str) -> tuple[list[dict[str, Any]], str | None]:
        if status_callback:
            status_callback(
                f"Chargement du modèle Whisper '{model_size}' (device={target_device}, compute={target_compute}) — téléchargement automatique si absent..."
            )
        model_kwargs: dict[str, Any] = {"device": target_device, "compute_type": target_compute}
        try:
            init_params = inspect.signature(WhisperModel).parameters
            if "cpu_threads" in init_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values()
            ):
                model_kwargs["cpu_threads"] = cpu_threads
        except (TypeError, ValueError):
            pass
        model = WhisperModel(model_size, **model_kwargs)
        if status_callback:
            status_callback(f"Modèle '{model_size}' prêt. Décodage et transcription en cours...")
        transcribe_kwargs: dict[str, Any] = {
            "language": language,
            "vad_filter": vad_filter,
            "chunk_length": chunk_length_sec,
        }
        try:
            tr_params = inspect.signature(model.transcribe).parameters
            if "beam_size" in tr_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in tr_params.values()
            ):
                transcribe_kwargs["beam_size"] = beam_size
        except (TypeError, ValueError):
            pass
        raw_segments, info = model.transcribe(audio_input, **transcribe_kwargs)
        det_lang = getattr(info, "language", None) or language
        collected: list[dict[str, Any]] = []
        for idx, seg in enumerate(raw_segments, start=1):
            if pause_check:
                while pause_check():
                    time.sleep(0.25)
            start_sec = round(float(seg.start), 3)
            end_sec = round(float(seg.end), 3)
            entry = {
                "segment_id": idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "start_tc": format_timecode(start_sec),
                "end_tc": format_timecode(end_sec),
                "text": str(seg.text).strip(),
            }
            collected.append(entry)

            if progress_callback:
                progress_callback(entry)

            if save_every_n > 0 and idx % save_every_n == 0:
                atomic_write_json(
                    index_path,
                    _build_index_payload(
                        audio_path=audio_path,
                        model_size=model_size,
                        language=det_lang,
                        segments=collected,
                        completed=False,
                    ),
                )
        return collected, det_lang

    try:
        segments, detected_language = _run_whisper(device, compute_type)
    except Exception as exc:
        err_lower = str(exc).lower()
        is_cuda_dll_error = any(
            token in err_lower for token in ("cublas", "cudnn", "cuda", "nvcuda", "dll")
        )
        if device != "cpu" and is_cuda_dll_error:
            if status_callback:
                status_callback(
                    f"GPU CUDA indisponible ({exc}), bascule automatique sur CPU (int8)..."
                )
            try:
                segments, detected_language = _run_whisper("cpu", "int8")
            except Exception as cpu_exc:
                raise TranscriptionError(
                    f"Échec de la transcription faster-whisper (repli CPU après erreur CUDA : {exc}) : {cpu_exc}"
                ) from cpu_exc
        else:
            raise TranscriptionError(f"Échec de la transcription faster-whisper : {exc}") from exc

    if diarization_enabled and segments:
        if status_callback:
            status_callback("Identification des intervenants (diarisation)...")
        assign_speakers_to_segments(segments, audio_input)

    final_payload = _build_index_payload(
        audio_path=audio_path,
        model_size=model_size,
        language=detected_language,
        segments=segments,
        completed=True,
    )
    atomic_write_json(index_path, final_payload)

    update_project_state(
        project_path,
        steps_patch={"transcribed": True},
        section_updates={
            "transcription": {
                "transcript_index_path": str(index_path.resolve()),
                "segment_count": len(segments),
                "language": detected_language,
                "model_size": model_size,
            }
        },
    )
    return final_payload
