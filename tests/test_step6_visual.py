"""Tests de l'Étape 6 : analyse visuelle (keyframes) et fusion texte + vidéo (B-roll).

Exécution :
    python -m unittest tests/test_step6_visual.py -v
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.exporters import export_all
from core.ingest import atomic_write_json, load_config, resolve_ffmpeg_binaries, update_project_state
from core.story_engine import build_story_skeleton
from core.transcriber import TRANSCRIPT_INDEX_FILENAME, format_timecode
from core.visual_analyzer import VISUAL_INDEX_FILENAME, analyze_video_visuals


class TestStep6VisualFusion(unittest.TestCase):
    """Tests d'intégration et de fusion multimodale texte + vidéo."""

    def test_visual_analysis_and_broll_fusion(self) -> None:
        cfg = load_config(APP_ROOT / "config.yaml")
        cfg["llm"]["api_key_env"] = "__OFFLINE__"
        cfg["story_engine"]["templates_path"] = str(APP_ROOT / "templates" / "story_arcs.json")
        cfg["story_engine"]["target_duration_sec"] = 20.0
        ffmpeg_bin, _ = resolve_ffmpeg_binaries(cfg)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            clip_path = tmp_path / "test_broll.mp4"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=6:size=320x240:rate=25",
                    "-c:v",
                    "libx264",
                    str(clip_path),
                ],
                check=True,
                capture_output=True,
            )

            project_dir = tmp_path / "projects" / "vis_proj"
            project_dir.mkdir(parents=True)
            update_project_state(
                project_dir,
                steps_patch={"ingested": True, "audio_extracted": True, "transcribed": True},
                section_updates={"source": {"media_path": str(clip_path), "duration_sec": 6.0}},
            )

            # Parole uniquement sur 0..2s ; 2..6s est muet -> doit devenir un candidat B-roll visuel
            atomic_write_json(
                project_dir / TRANSCRIPT_INDEX_FILENAME,
                {
                    "completed": True,
                    "segment_count": 1,
                    "segments": [
                        {
                            "segment_id": 1,
                            "start_sec": 0.0,
                            "end_sec": 2.0,
                            "start_tc": format_timecode(0.0),
                            "end_tc": format_timecode(2.0),
                            "text": "Accroche parlée au début.",
                        }
                    ],
                },
            )

            vis = analyze_video_visuals(project_dir, cfg, sample_interval_sec=2.0)
            self.assertGreaterEqual(vis["scene_count"], 2)
            self.assertTrue((project_dir / VISUAL_INDEX_FILENAME).is_file())

            skeleton = build_story_skeleton(
                project_dir, cfg, arc_id="documentary_classic", include_broll=True
            )
            self.assertTrue(any(p.get("is_broll") for p in skeleton["plans"]))

            exported = export_all(
                project_dir,
                cfg,
                formats=("json", "edl", "xml"),
                output_dir=tmp_path / "exports",
            )
            edl_txt = exported["edl"].read_text(encoding="utf-8")
            self.assertIn("[B-ROLL]", edl_txt)


if __name__ == "__main__":
    unittest.main()
