"""Module d'exportation de pré-montage (JSON, Markdown, EDL CMX 3600, XML).

Génère les fichiers d'échange dans ``export.output_dir`` à partir de
``story_skeleton.json`` et des métadonnées du projet.
"""

from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.dom import minidom

from core.audio_extract import (
    AUDIO_ANALYSIS_FILENAME,
    AUDIO_FILENAME,
    detect_silences,
    filter_speech_segments,
)
from core.ingest import atomic_write_json, load_project_state, resolve_ffmpeg_binaries
from core.story_engine import STORY_SKELETON_FILENAME, generate_youtube_chapters
from core.transcriber import TRANSCRIPT_INDEX_FILENAME, format_timecode


class ExportError(RuntimeError):
    """Erreur levée lors de l'exportation d'un pré-montage."""


def seconds_to_smpte(seconds: float, fps: float = 25.0) -> str:
    """Convertit une durée en secondes en timecode SMPTE ``HH:MM:SS:FF``."""
    fps_int = max(1, int(round(float(fps))))
    total_frames = max(0, int(round(float(seconds) * fps_int)))
    frames = total_frames % fps_int
    total_secs = total_frames // fps_int
    secs = total_secs % 60
    total_mins = total_secs // 60
    mins = total_mins % 60
    hours = total_mins // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


def _seconds_to_frames(seconds: float, fps: float = 25.0) -> int:
    fps_int = max(1, int(round(float(fps))))
    return max(0, int(round(float(seconds) * fps_int)))


def _resolve_export_context(
    project_dir: str | Path,
    config: dict[str, Any],
    output_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Path, float]:
    project_path = Path(project_dir)
    skeleton_path = project_path / STORY_SKELETON_FILENAME
    if not skeleton_path.is_file():
        raise FileNotFoundError(f"Squelette narratif introuvable : {skeleton_path}")

    with skeleton_path.open("r", encoding="utf-8") as handle:
        skeleton = json.load(handle)

    state = load_project_state(project_path)
    export_cfg = config.get("export", {})
    fps = float(export_cfg.get("default_fps") or export_cfg.get("fps") or 25.0)

    target_dir = Path(
        output_dir
        or export_cfg.get("output_dir")
        or config.get("app", {}).get("output_dir", "./exports")
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    return skeleton, state, target_dir, fps


def export_json(
    skeleton: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Exporte le squelette de pré-montage au format JSON structuré."""
    out = Path(output_path)
    atomic_write_json(out, skeleton)
    return out


def export_markdown(
    skeleton: dict[str, Any],
    state: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Exporte le pré-montage étape par étape au format Markdown lisible."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    media_path = state.get("source", {}).get("media_path", "Source inconnue")
    lines = [
        f"# Pré-montage : {skeleton.get('titre_projet', 'Projet Vidéo')}",
        "",
        f"- **Projet :** `{skeleton.get('project_id', '')}`",
        f"- **Source :** `{media_path}`",
        f"- **Arc narratif :** `{skeleton.get('arc_id', '')}` (mode `{skeleton.get('mode', '')}`)",
        f"- **Durée cible :** {skeleton.get('duree_cible_sec', 0)}s | **Durée sélectionnée :** {skeleton.get('duree_selectionnee_sec', 0)}s",
        f"- **Nombre de plans :** {skeleton.get('plan_count', 0)}",
        "",
    ]

    alertes = skeleton.get("alertes") or []
    if alertes:
        lines.append("## Alertes narratives")
        lines.append("")
        for alerte in alertes:
            lines.append(f"- ⚠️ {alerte}")
        lines.append("")

    lines.append("## Squelette étape par étape")
    lines.append("")

    plans = skeleton.get("plans") or []
    current_ordre = None
    for plan in plans:
        if plan["etape_ordre"] != current_ordre:
            current_ordre = plan["etape_ordre"]
            lines.append(f"### Étape {current_ordre} — {plan['nom_etape']}")
            lines.append("")

        seg_list = ", ".join(str(sid) for sid in plan.get("segment_ids", []))
        lines.append(
            f"- **Plan #{plan['plan_index']}** | `{plan['start_tc']}` → `{plan['end_tc']}` "
            f"({plan['duree_sec']}s) | Score : `{plan['score']}` | Segments : `[{seg_list}]`"
        )
        lines.append(f"  - **Résumé :** {plan.get('resume', '')}")
        if plan.get("note_montage"):
            lines.append(f"  - **Note de montage :** {plan['note_montage']}")
        lines.append("")

    yt_info = skeleton.get("youtube") or generate_youtube_chapters(skeleton)
    if yt_info.get("formatted_text"):
        lines.append("## Chapitres & Résumé YouTube")
        lines.append("")
        lines.append("```text")
        lines.append(yt_info["formatted_text"].strip())
        lines.append("```")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_edl(
    skeleton: dict[str, Any],
    state: dict[str, Any],
    output_path: str | Path,
    *,
    fps: float = 25.0,
) -> Path:
    """Exporte la timeline au format CMX 3600 EDL (``.edl``)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    title = str(skeleton.get("titre_projet", "VIDEO_DERUSH")).upper().replace("\n", " ")
    media_path = state.get("source", {}).get("media_path", "SOURCE_CLIP.MP4")
    clip_name = Path(media_path).name

    lines = [
        f"TITLE: {title}",
        "FCM: NON-DROP FRAME",
        "",
    ]

    rec_cursor_sec = 0.0
    for idx, plan in enumerate(skeleton.get("plans") or [], start=1):
        src_in_sec = float(plan["start_sec"])
        src_out_sec = float(plan["end_sec"])
        dur_sec = max(0.0, src_out_sec - src_in_sec)
        rec_in_sec = rec_cursor_sec
        rec_out_sec = rec_in_sec + dur_sec
        rec_cursor_sec = rec_out_sec

        src_in_tc = seconds_to_smpte(src_in_sec, fps)
        src_out_tc = seconds_to_smpte(src_out_sec, fps)
        rec_in_tc = seconds_to_smpte(rec_in_sec, fps)
        rec_out_tc = seconds_to_smpte(rec_out_sec, fps)

        lines.append(
            f"{idx:03d}  AX       V     C        {src_in_tc} {src_out_tc} {rec_in_tc} {rec_out_tc}"
        )
        lines.append(f"* FROM CLIP NAME: {clip_name}")
        note = plan.get("note_montage") or plan.get("resume") or ""
        lines.append(f"* COMMENT: [{plan['nom_etape']}] {note}".strip())
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_rate_el(parent: ET.Element, timebase: int, is_ntsc: str) -> ET.Element:
    rate = ET.SubElement(parent, "rate")
    ET.SubElement(rate, "timebase").text = str(timebase)
    ET.SubElement(rate, "ntsc").text = is_ntsc
    return rate


def _format_pathurl(media_path: str) -> str:
    p = Path(media_path)
    if p.is_absolute():
        return p.as_uri()
    return media_path


def _probe_media_xml_specs(
    media_path: str,
    source_info: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Détecte les vraies specs vidéo/audio (notamment ``channelcount`` total) via ffprobe."""
    meta = source_info.get("metadata", {}) if isinstance(source_info, dict) else {}
    video_meta = meta.get("video") or {}
    audio_meta = meta.get("audio") or {}

    specs: dict[str, Any] = {
        "width": int(source_info.get("width") or video_meta.get("width") or 1920),
        "height": int(source_info.get("height") or video_meta.get("height") or 1080),
        "duration_sec": float(source_info.get("duration_sec") or meta.get("duration_sec") or 0.0),
        "audio_channels": int(audio_meta.get("channels") or 2),
        "sample_rate": int(audio_meta.get("sample_rate") or 48000),
        "audio_stream_count": 1,
    }

    p = Path(media_path)
    if not p.is_file():
        return specs

    try:
        _, ffprobe_bin = resolve_ffmpeg_binaries(config)
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(p),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return specs
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]

        if v_streams:
            if v_streams[0].get("width"):
                specs["width"] = int(v_streams[0]["width"])
            if v_streams[0].get("height"):
                specs["height"] = int(v_streams[0]["height"])
        if a_streams:
            total_ch = sum(max(1, int(s.get("channels") or 1)) for s in a_streams)
            specs["audio_channels"] = total_ch
            specs["audio_stream_count"] = len(a_streams)
            if a_streams[0].get("sample_rate"):
                specs["sample_rate"] = int(a_streams[0]["sample_rate"])
        else:
            specs["audio_channels"] = 0
            specs["audio_stream_count"] = 0
        fmt_dur = (data.get("format") or {}).get("duration")
        if fmt_dur:
            specs["duration_sec"] = float(fmt_dur)
    except Exception:
        pass
    return specs


def export_xml(
    skeleton: dict[str, Any],
    state: dict[str, Any],
    output_path: str | Path,
    *,
    fps: float = 25.0,
    config: dict[str, Any] | None = None,
) -> Path:
    """Exporte la timeline au format XML montage (``<xmeml version="4">`` compatible Premiere/Resolve)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    timebase = max(1, int(round(float(fps))))
    is_ntsc = "TRUE" if abs(fps - 29.97) < 0.05 or abs(fps - 59.94) < 0.05 else "FALSE"

    source_info = state.get("source", {}) if isinstance(state, dict) else {}
    default_media_path = str(source_info.get("media_path") or "source_clip.mp4")

    plans = skeleton.get("plans") or []
    rec_cursor_frames = 0
    clip_entries: list[tuple[int, dict[str, Any], str, int, int, int, int, int]] = []
    file_ids: dict[str, str] = {}
    file_specs: dict[str, dict[str, Any]] = {}
    file_max_out: dict[str, int] = {}

    for idx, plan in enumerate(plans, start=1):
        plan_media = str(plan.get("media_path") or default_media_path)
        if plan_media not in file_ids:
            file_ids[plan_media] = f"file-{len(file_ids) + 1}"
            file_specs[plan_media] = _probe_media_xml_specs(
                plan_media,
                source_info if plan_media == default_media_path else {},
                config=config,
            )
        in_frames = _seconds_to_frames(float(plan["start_sec"]), fps)
        out_frames = _seconds_to_frames(float(plan["end_sec"]), fps)
        dur_frames = max(1, out_frames - in_frames)
        out_frames = in_frames + dur_frames
        start_frames = rec_cursor_frames
        end_frames = start_frames + dur_frames
        rec_cursor_frames = end_frames
        file_max_out[plan_media] = max(file_max_out.get(plan_media, 0), out_frames)
        clip_entries.append((idx, plan, plan_media, in_frames, out_frames, dur_frames, start_frames, end_frames))

    default_specs = file_specs.get(default_media_path) or _probe_media_xml_specs(
        default_media_path, source_info, config=config
    )
    seq_width = int(default_specs["width"])
    seq_height = int(default_specs["height"])
    seq_samplerate = int(default_specs["sample_rate"])
    max_audio_tracks = max(
        (int(sp["audio_stream_count"]) for sp in file_specs.values()),
        default=1,
    )

    total_dur_frames = rec_cursor_frames or _seconds_to_frames(
        float(skeleton.get("duree_selectionnee_sec", 0.0)), fps
    )

    root = ET.Element("xmeml", version="4")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    ET.SubElement(sequence, "name").text = str(skeleton.get("titre_projet", "Video Derush"))
    ET.SubElement(sequence, "duration").text = str(total_dur_frames)
    _build_rate_el(sequence, timebase, is_ntsc)

    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    v_format = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_format, "samplecharacteristics")
    _build_rate_el(v_sc, timebase, is_ntsc)
    ET.SubElement(v_sc, "width").text = str(seq_width)
    ET.SubElement(v_sc, "height").text = str(seq_height)
    video_track = ET.SubElement(video, "track")

    audio = ET.SubElement(media, "audio")
    if max_audio_tracks > 0:
        a_format = ET.SubElement(audio, "format")
        a_sc = ET.SubElement(a_format, "samplecharacteristics")
        ET.SubElement(a_sc, "depth").text = "16"
        ET.SubElement(a_sc, "samplerate").text = str(seq_samplerate)
    audio_tracks = [ET.SubElement(audio, "track") for _ in range(max_audio_tracks)]

    defined_file_ids: set[str] = set()
    for idx, plan, plan_media, in_frames, out_frames, dur_frames, start_frames, end_frames in clip_entries:
        clip_name = Path(plan_media).name
        file_id = file_ids[plan_media]
        sp = file_specs[plan_media]
        plan_label = f"{plan.get('nom_etape', 'Plan')} - Plan {plan.get('plan_index', idx)}"
        file_dur_frames = max(
            file_max_out.get(plan_media, out_frames),
            _seconds_to_frames(float(sp["duration_sec"]), fps),
        )

        # Clip vidéo
        clipitem = ET.SubElement(video_track, "clipitem", id=f"clipitem-{idx}")
        ET.SubElement(clipitem, "name").text = plan_label
        ET.SubElement(clipitem, "duration").text = str(dur_frames)
        _build_rate_el(clipitem, timebase, is_ntsc)
        ET.SubElement(clipitem, "start").text = str(start_frames)
        ET.SubElement(clipitem, "end").text = str(end_frames)
        ET.SubElement(clipitem, "in").text = str(in_frames)
        ET.SubElement(clipitem, "out").text = str(out_frames)

        if file_id not in defined_file_ids:
            defined_file_ids.add(file_id)
            file_el = ET.SubElement(clipitem, "file", id=file_id)
            ET.SubElement(file_el, "name").text = clip_name
            ET.SubElement(file_el, "pathurl").text = _format_pathurl(plan_media)
            _build_rate_el(file_el, timebase, is_ntsc)
            ET.SubElement(file_el, "duration").text = str(file_dur_frames)
            f_media = ET.SubElement(file_el, "media")
            f_video = ET.SubElement(f_media, "video")
            f_vsc = ET.SubElement(f_video, "samplecharacteristics")
            ET.SubElement(f_vsc, "width").text = str(sp["width"])
            ET.SubElement(f_vsc, "height").text = str(sp["height"])
            if int(sp["audio_channels"]) > 0:
                f_audio = ET.SubElement(f_media, "audio")
                ET.SubElement(f_audio, "channelcount").text = str(sp["audio_channels"])
                f_asc = ET.SubElement(f_audio, "samplecharacteristics")
                ET.SubElement(f_asc, "depth").text = "16"
                ET.SubElement(f_asc, "samplerate").text = str(sp["sample_rate"])
        else:
            ET.SubElement(clipitem, "file", id=file_id)

        marker = ET.SubElement(clipitem, "marker")
        ET.SubElement(marker, "name").text = str(plan.get("nom_etape", ""))
        ET.SubElement(marker, "comment").text = str(plan.get("note_montage") or plan.get("resume") or "")
        ET.SubElement(marker, "in").text = str(in_frames)
        ET.SubElement(marker, "out").text = str(out_frames)

        # Clips audio liés (une piste par flux audio du fichier source)
        for t_idx in range(1, int(sp["audio_stream_count"]) + 1):
            a_clip = ET.SubElement(audio_tracks[t_idx - 1], "clipitem", id=f"clipitem-audio-{idx}-t{t_idx}")
            ET.SubElement(a_clip, "name").text = plan_label
            ET.SubElement(a_clip, "duration").text = str(dur_frames)
            _build_rate_el(a_clip, timebase, is_ntsc)
            ET.SubElement(a_clip, "start").text = str(start_frames)
            ET.SubElement(a_clip, "end").text = str(end_frames)
            ET.SubElement(a_clip, "in").text = str(in_frames)
            ET.SubElement(a_clip, "out").text = str(out_frames)
            ET.SubElement(a_clip, "file", id=file_id)
            src_track = ET.SubElement(a_clip, "sourcetrack")
            ET.SubElement(src_track, "mediatype").text = "audio"
            ET.SubElement(src_track, "trackindex").text = str(t_idx)

    raw_xml = ET.tostring(root, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8")
    # Insère <!DOCTYPE xmeml> requis par certains importeurs NLE (Premiere / Resolve / FCP7)
    header = b'<?xml version="1.0" encoding="utf-8"?>\n'
    if pretty_xml.startswith(header):
        pretty_xml = header + b"<!DOCTYPE xmeml>\n" + pretty_xml[len(header):]
    out.write_bytes(pretty_xml)
    return out


def export_srt(
    transcript_data: dict[str, Any],
    output_path: str | Path,
    *,
    include_speaker: bool = True,
) -> Path:
    """Exporte la transcription horodatée au format SubRip (``.srt``)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, seg in enumerate(transcript_data.get("segments") or [], start=1):
        start_tc = format_timecode(float(seg["start_sec"])).replace(".", ",")
        end_tc = format_timecode(float(seg["end_sec"])).replace(".", ",")
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        speaker = str(seg.get("speaker", "")).strip()
        if include_speaker and speaker:
            text = f"[{speaker}] {text}"
        lines.extend([str(idx), f"{start_tc} --> {end_tc}", text, ""])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_vtt(
    transcript_data: dict[str, Any],
    output_path: str | Path,
    *,
    include_speaker: bool = True,
) -> Path:
    """Exporte la transcription horodatée au format WebVTT (``.vtt``)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["WEBVTT", ""]
    for seg in transcript_data.get("segments") or []:
        start_tc = format_timecode(float(seg["start_sec"]))
        end_tc = format_timecode(float(seg["end_sec"]))
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        speaker = str(seg.get("speaker", "")).strip()
        if include_speaker and speaker:
            text = f"<v {speaker}>{text}"
        lines.extend([f"{start_tc} --> {end_tc}", text, ""])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_youtube_txt(
    skeleton: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Exporte le résumé et les chapitres YouTube dans un fichier texte."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    yt_info = skeleton.get("youtube") or generate_youtube_chapters(skeleton)
    out.write_text(str(yt_info.get("formatted_text", "")), encoding="utf-8")
    return out


def build_jump_cut_skeleton(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    min_silence_sec: float = 1.5,
    noise_db: float = -35.0,
    use_existing_skeleton: bool = True,
) -> dict[str, Any]:
    """Construit une timeline nettoyée des temps morts (>= ``min_silence_sec``)."""
    project_path = Path(project_dir)
    state = load_project_state(project_path)
    analysis_path = project_path / AUDIO_ANALYSIS_FILENAME
    audio_wav_path = Path(state.get("audio", {}).get("audio_path") or (project_path / AUDIO_FILENAME))

    silences: list[dict[str, float]] = []
    duration_sec = float(state.get("audio", {}).get("duration_sec") or state.get("source", {}).get("duration_sec") or 0.0)
    speech_segments: list[tuple[float, float]] = []

    need_reanalyze = True
    if analysis_path.is_file():
        with analysis_path.open("r", encoding="utf-8") as handle:
            analysis = json.load(handle)
        duration_sec = float(analysis.get("duration_sec") or duration_sec)
        analyzed_enabled = analysis.get("detect_silences_enabled", True)
        analyzed_db = float(analysis.get("silence_noise_db", noise_db))
        analyzed_min = float(analysis.get("silence_min_duration_sec", min_silence_sec))
        if analyzed_enabled and abs(analyzed_db - noise_db) < 0.1 and min_silence_sec >= analyzed_min:
            silences = analysis.get("silences") or []
            _, speech_segments = filter_speech_segments(
                silences, duration_sec, min_silence_sec=min_silence_sec
            )
            need_reanalyze = False

    if need_reanalyze:
        if not audio_wav_path.is_file():
            raise FileNotFoundError(f"Piste audio introuvable pour le Jump Cut : {audio_wav_path}")
        ffmpeg_bin, _ = resolve_ffmpeg_binaries(config)
        silences, speech_segments = detect_silences(
            audio_wav_path,
            ffmpeg_bin,
            duration_sec,
            noise_db=noise_db,
            min_duration_sec=min_silence_sec,
        )

    skeleton_path = project_path / STORY_SKELETON_FILENAME
    plans: list[dict[str, Any]] = []
    base_title = f"{project_path.name} (Jump Cut)"
    if use_existing_skeleton and skeleton_path.is_file():
        with skeleton_path.open("r", encoding="utf-8") as handle:
            base_skel = json.load(handle)
        base_title = f"{base_skel.get('titre_projet', project_path.name)} (Jump Cut)"
        idx_counter = 1
        for plan in base_skel.get("plans") or []:
            p_start = float(plan["start_sec"])
            p_end = float(plan["end_sec"])
            for s_start, s_end in speech_segments:
                o_start = max(p_start, float(s_start))
                o_end = min(p_end, float(s_end))
                if o_end - o_start >= 0.2:
                    plans.append(
                        {
                            "plan_index": idx_counter,
                            "etape_ordre": plan.get("etape_ordre", 1),
                            "nom_etape": plan.get("nom_etape", "Jump Cut"),
                            "segment_ids": plan.get("segment_ids", []),
                            "start_sec": round(o_start, 3),
                            "end_sec": round(o_end, 3),
                            "start_tc": format_timecode(o_start),
                            "end_tc": format_timecode(o_end),
                            "duree_sec": round(o_end - o_start, 3),
                            "score": plan.get("score", 1.0),
                            "resume": plan.get("resume", ""),
                            "note_montage": f"Jump Cut (silence >= {min_silence_sec}s retiré)",
                        }
                    )
                    idx_counter += 1
    else:
        for idx, (s_start, s_end) in enumerate(speech_segments, start=1):
            if s_end - s_start < 0.2:
                continue
            plans.append(
                {
                    "plan_index": idx,
                    "etape_ordre": 1,
                    "nom_etape": "Segment actif",
                    "segment_ids": [],
                    "start_sec": round(float(s_start), 3),
                    "end_sec": round(float(s_end), 3),
                    "start_tc": format_timecode(float(s_start)),
                    "end_tc": format_timecode(float(s_end)),
                    "duree_sec": round(float(s_end) - float(s_start), 3),
                    "score": 1.0,
                    "resume": f"Segment actif #{idx}",
                    "note_montage": f"Jump Cut (silence >= {min_silence_sec}s retiré)",
                }
            )

    total_sel = round(sum(float(p["duree_sec"]) for p in plans), 3)
    return {
        "project_id": state.get("project_id", project_path.name),
        "titre_projet": base_title,
        "arc_id": "jump_cut",
        "mode": "jump_cut",
        "duree_cible_sec": total_sel,
        "duree_selectionnee_sec": total_sel,
        "plan_count": len(plans),
        "plans": plans,
        "alertes": [],
    }


def export_subtitles(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    fmt: str = "srt",
    output_dir: str | Path | None = None,
    include_speaker: bool = True,
) -> Path:
    """Exporte ``transcript_index.json`` en ``.srt`` ou ``.vtt`` dans ``export.output_dir``."""
    project_path = Path(project_dir)
    index_path = project_path / TRANSCRIPT_INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Index de transcription introuvable : {index_path}")
    with index_path.open("r", encoding="utf-8") as handle:
        transcript_data = json.load(handle)

    state = load_project_state(project_path)
    export_cfg = config.get("export", {})
    target_dir = Path(
        output_dir
        or export_cfg.get("output_dir")
        or config.get("app", {}).get("output_dir", "./exports")
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    project_id = str(state.get("project_id") or project_path.name)

    fmt_lower = fmt.lower().strip()
    if fmt_lower == "srt":
        return export_srt(transcript_data, target_dir / f"{project_id}_subtitles.srt", include_speaker=include_speaker)
    if fmt_lower == "vtt":
        return export_vtt(transcript_data, target_dir / f"{project_id}_subtitles.vtt", include_speaker=include_speaker)
    raise ExportError(f"Format sous-titres non supporté : '{fmt}'")


def export_all(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    formats: tuple[str, ...] = ("json", "md", "edl", "xml"),
    output_dir: str | Path | None = None,
    jump_cut_min_silence_sec: float | None = None,
    jump_cut_noise_db: float | None = None,
) -> dict[str, Path]:
    """Génère les exports demandés pour un projet dans ``export.output_dir``."""
    project_path = Path(project_dir)
    export_cfg = config.get("export", {})
    audio_cfg = config.get("audio", {})
    fps = float(export_cfg.get("default_fps") or export_cfg.get("fps") or 25.0)
    target_dir = Path(
        output_dir
        or export_cfg.get("output_dir")
        or config.get("app", {}).get("output_dir", "./exports")
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    state = load_project_state(project_path)
    project_id = str(state.get("project_id") or project_path.name)
    exported: dict[str, Path] = {}

    skeleton_formats = {"json", "md", "markdown", "edl", "xml", "fcpxml", "youtube"}
    skeleton: dict[str, Any] | None = None
    if any(f.lower().strip() in skeleton_formats for f in formats):
        skeleton, state, target_dir, fps = _resolve_export_context(
            project_dir, config, output_dir=output_dir
        )
        project_id = str(skeleton.get("project_id") or project_path.name)

    jump_skel: dict[str, Any] | None = None
    if any(f.lower().strip() in ("jumpcut_edl", "jumpcut_xml") for f in formats):
        min_sil = float(
            jump_cut_min_silence_sec
            if jump_cut_min_silence_sec is not None
            else audio_cfg.get("silence_min_duration_sec", 1.5)
        )
        n_db = float(
            jump_cut_noise_db
            if jump_cut_noise_db is not None
            else audio_cfg.get("silence_noise_db", -35.0)
        )
        jump_skel = build_jump_cut_skeleton(
            project_path,
            config,
            min_silence_sec=min_sil,
            noise_db=n_db,
        )

    for fmt in formats:
        fmt_lower = fmt.lower().strip()
        if fmt_lower == "json" and skeleton is not None:
            exported["json"] = export_json(skeleton, target_dir / f"{project_id}_skeleton.json")
        elif fmt_lower in ("md", "markdown") and skeleton is not None:
            exported["md"] = export_markdown(skeleton, state, target_dir / f"{project_id}_derush.md")
        elif fmt_lower == "edl" and skeleton is not None:
            exported["edl"] = export_edl(skeleton, state, target_dir / f"{project_id}_timeline.edl", fps=fps)
        elif fmt_lower in ("xml", "fcpxml") and skeleton is not None:
            exported["xml"] = export_xml(
                skeleton, state, target_dir / f"{project_id}_timeline.xml", fps=fps, config=config
            )
        elif fmt_lower == "youtube" and skeleton is not None:
            exported["youtube"] = export_youtube_txt(skeleton, target_dir / f"{project_id}_youtube.txt")
        elif fmt_lower in ("srt", "vtt"):
            exported[fmt_lower] = export_subtitles(project_path, config, fmt=fmt_lower, output_dir=target_dir)
        elif fmt_lower == "jumpcut_edl" and jump_skel is not None:
            exported["jumpcut_edl"] = export_edl(jump_skel, state, target_dir / f"{project_id}_jumpcut.edl", fps=fps)
        elif fmt_lower == "jumpcut_xml" and jump_skel is not None:
            exported["jumpcut_xml"] = export_xml(
                jump_skel, state, target_dir / f"{project_id}_jumpcut.xml", fps=fps, config=config
            )
        else:
            raise ExportError(f"Format d'export non supporté : '{fmt}'")

    return exported
