"""Tests de l'Étape 5 : mots-clés prioritaires, chapitres YouTube, SRT/VTT, diarisation et Jump Cut.

Exécution :
    python -m unittest tests/test_step5_features.py -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.audio_extract import extract_and_analyze_audio
from core.exporters import export_all
from core.hardware_scan import recommend_settings, scan_hardware
from core.ingest import atomic_write_json, update_project_state
from core.story_engine import build_story_skeleton
from core.transcriber import TRANSCRIPT_INDEX_FILENAME, assign_speakers_to_segments, format_timecode


class TestStep5Features(unittest.TestCase):
    """Tests unitaires des nouvelles fonctionnalités monteur."""

    def test_priority_keywords_youtube_chapters_and_srt_vtt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            project_dir = tmp_path / "projects" / "feat_test"
            project_dir.mkdir(parents=True)
            export_dir = tmp_path / "exports"

            segments = [
                {
                    "segment_id": 1,
                    "start_sec": 0.0,
                    "end_sec": 8.0,
                    "start_tc": format_timecode(0.0),
                    "end_tc": format_timecode(8.0),
                    "text": "Introduction classique de la vidéo.",
                    "speaker": "Intervenant 1",
                },
                {
                    "segment_id": 2,
                    "start_sec": 8.5,
                    "end_sec": 18.5,
                    "start_tc": format_timecode(8.5),
                    "end_tc": format_timecode(18.5),
                    "text": "Voici le secret incroyable du montage rapide.",
                    "speaker": "Intervenant 2",
                },
                {
                    "segment_id": 3,
                    "start_sec": 20.0,
                    "end_sec": 30.0,
                    "start_tc": format_timecode(20.0),
                    "end_tc": format_timecode(30.0),
                    "text": "Conclusion finale et prochaines étapes.",
                    "speaker": "Intervenant 1",
                },
            ]
            atomic_write_json(
                project_dir / TRANSCRIPT_INDEX_FILENAME,
                {"completed": True, "segment_count": 3, "segments": segments},
            )
            update_project_state(
                project_dir,
                steps_patch={"ingested": True, "audio_extracted": True, "transcribed": True},
                section_updates={"source": {"media_path": str(tmp_path / "rush.mp4")}},
            )

            cfg = {
                "story_engine": {
                    "templates_path": str(APP_ROOT / "templates" / "story_arcs.json"),
                    "target_duration_sec": 30.0,
                    "min_clip_duration_sec": 2.0,
                    "max_clip_duration_sec": 20.0,
                },
                "llm": {"api_key_env": "__OFFLINE__"},
                "export": {"output_dir": str(export_dir), "default_fps": 25},
            }

            skeleton = build_story_skeleton(
                project_dir,
                cfg,
                arc_id="documentary_classic",
                priority_keywords=["secret incroyable"],
            )
            self.assertTrue(
                any("secret incroyable" in p.get("matched_keywords", []) for p in skeleton["plans"])
            )
            self.assertIn("youtube", skeleton)
            self.assertIn("00:00", skeleton["youtube"]["formatted_text"])

            exported = export_all(
                project_dir,
                cfg,
                formats=("json", "md", "edl", "xml", "srt", "vtt", "youtube"),
                output_dir=export_dir,
            )
            srt_txt = exported["srt"].read_text(encoding="utf-8")
            vtt_txt = exported["vtt"].read_text(encoding="utf-8")
            yt_txt = exported["youtube"].read_text(encoding="utf-8")
            self.assertIn("00:00:08,500 --> 00:00:18,500", srt_txt)
            self.assertIn("[Intervenant 2]", srt_txt)
            self.assertTrue(vtt_txt.startswith("WEBVTT"))
            self.assertIn("<v Intervenant 2>", vtt_txt)
            self.assertIn("Chapitres :", yt_txt)

    def test_optional_silence_detection_off_and_jump_cut_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            project_dir = tmp_path / "projects" / "jc_test"
            project_dir.mkdir(parents=True)
            media = tmp_path / "clip.mp4"
            media.write_bytes(b"fake")
            export_dir = tmp_path / "exports"

            update_project_state(
                project_dir,
                steps_patch={"ingested": True},
                section_updates={"source": {"media_path": str(media), "duration_sec": 20.0}},
            )

            def fake_run(cmd, capture_output=True, text=True, check=False):
                exe = Path(cmd[0]).name.lower()
                if "ffprobe" in exe:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=json.dumps({"format": {"duration": "20.0"}, "streams": []}), stderr=""
                    )
                if "ffmpeg" in exe:
                    if "-af" in cmd:
                        stderr = (
                            "[silencedetect @ 0x1] silence_start: 5.0\n"
                            "[silencedetect @ 0x1] silence_end: 8.0 | silence_duration: 3.0\n"
                            "[silencedetect @ 0x1] silence_start: 12.0\n"
                            "[silencedetect @ 0x1] silence_end: 13.0 | silence_duration: 1.0\n"
                        )
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)
                    Path(cmd[-1]).write_bytes(b"RIFFfakewav")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(cmd)

            cfg = {
                "audio": {
                    "sample_rate": 16000,
                    "channels": 1,
                    "detect_silences_enabled": False,
                    "silence_min_duration_sec": 1.5,
                    "silence_noise_db": -35.0,
                },
                "export": {"output_dir": str(export_dir), "default_fps": 25},
            }

            with (
                patch("core.audio_extract.resolve_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")),
                patch("core.exporters.resolve_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")),
                patch("core.audio_extract.subprocess.run", side_effect=fake_run),
                patch("core.ingest.subprocess.run", side_effect=fake_run),
            ):
                # 1. Option désactivée par défaut : aucune détection de silence exécutée
                audio_res = extract_and_analyze_audio(project_dir, cfg, detect_silences_enabled=False)
                self.assertEqual(audio_res["silences"], [])
                self.assertEqual(audio_res["speech_segments"], [(0.0, 20.0)])

                # 2. Export Jump Cut à la demande avec seuil réglable (2.0s -> garde pause de 1s, coupe pause de 3s)
                exported = export_all(
                    project_dir,
                    cfg,
                    formats=("jumpcut_edl", "jumpcut_xml"),
                    output_dir=export_dir,
                    jump_cut_min_silence_sec=2.0,
                )
                edl_txt = exported["jumpcut_edl"].read_text(encoding="utf-8")
                self.assertIn("00:00:00:00 00:00:05:00", edl_txt)
                tree = ET.parse(exported["jumpcut_xml"])
                self.assertGreaterEqual(len(tree.getroot().findall(".//clipitem")), 2)

    def test_assign_speakers_heuristic(self) -> None:
        segs = [
            {"segment_id": 1, "start_sec": 0.0, "end_sec": 3.0, "text": "Bonjour"},
            {"segment_id": 2, "start_sec": 5.5, "end_sec": 8.0, "text": "Salut"},
        ]
        assign_speakers_to_segments(segs, audio_samples=None)
        self.assertEqual(segs[0]["speaker"], "Intervenant 1")
        self.assertEqual(segs[1]["speaker"], "Intervenant 2")

    def test_hardware_recommendations_and_scan(self) -> None:
        rec_rtx_ready = recommend_settings(
            cpu_cores=24,
            ram_gb=64.0,
            gpus=[{"name": "NVIDIA GeForce RTX 5070", "vendor": "nvidia", "vram_gb": 12.0}],
            has_nvidia_driver=True,
            cuda_12_ready=True,
        )
        self.assertEqual(rec_rtx_ready["recommended_model"], "large-v3-turbo")
        self.assertEqual(rec_rtx_ready["recommended_device"], "cuda")
        self.assertFalse(rec_rtx_ready["needs_cuda_install"])

        rec_rtx_missing_cuda = recommend_settings(
            cpu_cores=24,
            ram_gb=64.0,
            gpus=[{"name": "NVIDIA GeForce RTX 5070", "vendor": "nvidia", "vram_gb": 12.0}],
            has_nvidia_driver=True,
            cuda_12_ready=False,
        )
        self.assertTrue(rec_rtx_missing_cuda["needs_cuda_install"])
        self.assertFalse(rec_rtx_missing_cuda["needs_driver_install"])

        rec_cpu_only = recommend_settings(
            cpu_cores=8,
            ram_gb=16.0,
            gpus=[{"name": "Intel UHD Graphics", "vendor": "intel", "vram_gb": 1.0}],
            has_nvidia_driver=False,
            cuda_12_ready=False,
        )
        self.assertEqual(rec_cpu_only["recommended_model"], "small")
        self.assertEqual(rec_cpu_only["recommended_device"], "cpu")

        hw = scan_hardware()
        self.assertGreater(hw["cpu_cores"], 0)
        self.assertIn("recommended_model", hw)


if __name__ == "__main__":
    unittest.main()
