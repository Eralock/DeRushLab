"""Tests de l'Étape 2 : ingestion, extraction audio, détection de silences et transcription.

Exécution :
    python -m unittest tests/test_step2.py -v
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.audio_extract import (
    AUDIO_FILENAME,
    extract_and_analyze_audio,
    parse_silencedetect_output,
)
from core.ingest import (
    ingest_source,
    load_config,
    load_project_state,
    resolve_ffmpeg_binaries,
)
from core.transcriber import (
    TRANSCRIPT_INDEX_FILENAME,
    format_timecode,
    transcribe_project,
)

HAS_YAML = importlib.util.find_spec("yaml") is not None

try:
    _cfg = load_config(APP_ROOT / "config.yaml") if HAS_YAML else {}
    resolve_ffmpeg_binaries(_cfg)
    HAS_FFMPEG = True
except FileNotFoundError:
    HAS_FFMPEG = False

HAS_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None


SAMPLE_CONFIG = {
    "app": {
        "name": "Video Derush App",
        "version": "0.1.0",
        "work_dir": "./projects",
        "output_dir": "./exports",
        "ffmpeg_path": "",
    },
    "ingest": {
        "supported_extensions": [".mp4", ".mkv", ".mov", ".avi", ".webm", ".mxf"],
        "recursive": True,
    },
    "audio": {
        "sample_rate": 16000,
        "channels": 1,
        "format": "wav",
        "silence_noise_db": -35.0,
        "silence_min_duration_sec": 1.0,
    },
    "transcription": {
        "model_size": "tiny",
        "device": "cpu",
        "compute_type": "int8",
        "language": "fr",
        "vad_filter": True,
        "chunk_length_sec": 30,
    },
}


class TestStep2Unit(unittest.TestCase):
    """Tests unitaires (avec mocks si FFmpeg / faster-whisper sont absents)."""

    @unittest.skipUnless(HAS_YAML, "PyYAML non installé dans l'environnement courant")
    def test_load_config_yaml(self) -> None:
        cfg = load_config(APP_ROOT / "config.yaml")
        self.assertIn("app", cfg)
        self.assertIn("ingest", cfg)
        self.assertIn("audio", cfg)
        self.assertIn("transcription", cfg)
        self.assertEqual(cfg["audio"]["sample_rate"], 16000)
        self.assertEqual(cfg["audio"]["channels"], 1)

    def test_format_timecode(self) -> None:
        self.assertEqual(format_timecode(0.0), "00:00:00.000")
        self.assertEqual(format_timecode(65.432), "00:01:05.432")
        self.assertEqual(format_timecode(3661.5), "01:01:01.500")

    def test_parse_silencedetect_output(self) -> None:
        stderr = (
            "[silencedetect @ 0x1] silence_start: 1.5\n"
            "[silencedetect @ 0x1] silence_end: 3.0 | silence_duration: 1.5\n"
            "[silencedetect @ 0x1] silence_start: 8.0\n"
        )
        silences, speech_segments = parse_silencedetect_output(stderr, total_duration_sec=10.0)
        self.assertEqual(len(silences), 2)
        self.assertEqual(silences[0], {"start_sec": 1.5, "end_sec": 3.0, "duration_sec": 1.5})
        self.assertEqual(silences[1], {"start_sec": 8.0, "end_sec": 10.0, "duration_sec": 2.0})
        self.assertEqual(speech_segments, [(0.0, 1.5), (3.0, 8.0)])

    def test_pipeline_local_file_mocked_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            video_file = tmp_path / "rush_interview.mp4"
            video_file.write_bytes(b"fake-mp4-bytes")
            projects_root = tmp_path / "projects"

            ffprobe_payload = json.dumps(
                {
                    "format": {"duration": "10.0", "format_name": "mov,mp4", "bit_rate": "500000"},
                    "streams": [
                        {
                            "codec_type": "video",
                            "codec_name": "h264",
                            "width": 1280,
                            "height": 720,
                            "avg_frame_rate": "25/1",
                        },
                        {
                            "codec_type": "audio",
                            "codec_name": "aac",
                            "sample_rate": "48000",
                            "channels": 2,
                        },
                    ],
                }
            )

            def fake_subprocess_run(cmd, capture_output=True, text=True, check=False):
                exe = Path(cmd[0]).name.lower()
                if "ffprobe" in exe:
                    return subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_payload, stderr="")
                if "ffmpeg" in exe:
                    if "-af" in cmd:
                        stderr = (
                            "[silencedetect @ 0x1] silence_start: 4.0\n"
                            "[silencedetect @ 0x1] silence_end: 6.0 | silence_duration: 2.0\n"
                        )
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)
                    out_wav = Path(cmd[-1])
                    out_wav.write_bytes(b"RIFFfakewavdata")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"Commande inattendue : {cmd}")

            class FakeWhisperModel:
                def __init__(self, model_size, device="auto", compute_type="auto"):
                    self.model_size = model_size

                def transcribe(self, audio_path, language=None, vad_filter=True, chunk_length=30):
                    segs = [
                        SimpleNamespace(start=0.2, end=3.8, text=" Bonjour et bienvenue."),
                        SimpleNamespace(start=6.1, end=9.5, text=" Voici la suite du tournage."),
                    ]
                    info = SimpleNamespace(language=language or "fr")
                    return iter(segs), info

            fake_fw_module = types.ModuleType("faster_whisper")
            fake_fw_module.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]

            with (
                patch("core.ingest.resolve_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")),
                patch("core.audio_extract.resolve_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")),
                patch("core.ingest.subprocess.run", side_effect=fake_subprocess_run),
                patch("core.audio_extract.subprocess.run", side_effect=fake_subprocess_run),
                patch.dict(sys.modules, {"faster_whisper": fake_fw_module}),
            ):
                state = ingest_source(
                    video_file,
                    SAMPLE_CONFIG,
                    project_id="test_rush",
                    projects_root=projects_root,
                )
                self.assertTrue(state["steps"]["ingested"])
                project_dir = Path(state["project_dir"])

                audio_res = extract_and_analyze_audio(project_dir, SAMPLE_CONFIG)
                self.assertTrue(Path(audio_res["audio_path"]).name == AUDIO_FILENAME)
                self.assertEqual(audio_res["speech_segments"], [(0.0, 4.0), (6.0, 10.0)])

                transcript = transcribe_project(project_dir, SAMPLE_CONFIG, save_every_n=1)
                self.assertTrue(transcript["completed"])
                self.assertEqual(transcript["segment_count"], 2)
                self.assertEqual(transcript["segments"][0]["start_tc"], "00:00:00.200")
                self.assertEqual(transcript["segments"][1]["text"], "Voici la suite du tournage.")
                self.assertTrue((project_dir / TRANSCRIPT_INDEX_FILENAME).is_file())

                final_state = load_project_state(project_dir)
                self.assertEqual(
                    final_state["steps"],
                    {"ingested": True, "audio_extracted": True, "transcribed": True},
                )

                # Vérifie la reprise sans recalcul (WhisperModel ne doit pas être rappelé)
                with patch.object(FakeWhisperModel, "transcribe", side_effect=AssertionError("Ne doit pas relancer")):
                    resumed = transcribe_project(project_dir, SAMPLE_CONFIG)
                    self.assertEqual(resumed["segment_count"], 2)

    def test_cuda_cublas_error_falls_back_to_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            project_dir = Path(tmp_dir) / "cuda_fallback"
            project_dir.mkdir(parents=True)
            (project_dir / AUDIO_FILENAME).write_bytes(b"RIFFfakewavdata")

            calls: list[tuple[str, str]] = []

            class FallbackWhisperModel:
                def __init__(self, model_size, device="auto", compute_type="auto"):
                    calls.append((device, compute_type))
                    self.device = device

                def transcribe(self, audio_path, language=None, vad_filter=False, chunk_length=30):
                    if self.device != "cpu":
                        raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                    segs = [SimpleNamespace(start=0.0, end=2.0, text="Repli CPU OK.")]
                    return iter(segs), SimpleNamespace(language="fr")

            fake_fw_module = types.ModuleType("faster_whisper")
            fake_fw_module.WhisperModel = FallbackWhisperModel  # type: ignore[attr-defined]

            cfg = {
                "transcription": {
                    "model_size": "large-v3",
                    "device": "auto",
                    "compute_type": "auto",
                    "language": "fr",
                    "vad_filter": False,
                    "chunk_length_sec": 30,
                }
            }
            with patch.dict(sys.modules, {"faster_whisper": fake_fw_module}):
                res = transcribe_project(project_dir, cfg, force=True)
            self.assertEqual(calls, [("auto", "auto"), ("cpu", "int8")])
            self.assertEqual(res["segments"][0]["text"], "Repli CPU OK.")


class TestStep2Integration(unittest.TestCase):
    """Test d'intégration réel (exécuté uniquement si FFmpeg + faster-whisper + PyYAML sont présents)."""

    @unittest.skipUnless(
        HAS_YAML and HAS_FFMPEG and HAS_FASTER_WHISPER,
        "Dépendances réelles absentes (PyYAML, ffmpeg/ffprobe ou faster-whisper)",
    )
    def test_real_ffmpeg_and_whisper_clip(self) -> None:
        cfg = load_config(APP_ROOT / "config.yaml")
        cfg["transcription"]["model_size"] = "tiny"
        cfg["transcription"]["device"] = "cpu"
        cfg["transcription"]["compute_type"] = "int8"

        ffmpeg_bin, _ = resolve_ffmpeg_binaries(cfg)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            clip_path = tmp_path / "synthetic_clip.mp4"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=320x240:d=2",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=16000:cl=mono:d=2",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    str(clip_path),
                ],
                check=True,
                capture_output=True,
            )

            state = ingest_source(clip_path, cfg, project_id="real_clip", projects_root=tmp_path / "projects")
            project_dir = Path(state["project_dir"])
            audio_res = extract_and_analyze_audio(project_dir, cfg)
            self.assertTrue(Path(audio_res["audio_path"]).is_file())

            transcript = transcribe_project(project_dir, cfg)
            self.assertTrue(transcript["completed"])
            self.assertTrue((project_dir / TRANSCRIPT_INDEX_FILENAME).is_file())


if __name__ == "__main__":
    unittest.main()
