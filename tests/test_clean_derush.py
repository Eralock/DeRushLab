"""Tests unitaires pour build_clean_derush (mode Dérush Propre universel)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.exporters import export_all
from core.story_engine import build_clean_derush, filter_repeated_and_hesitation_segments


class TestCleanDerush(unittest.TestCase):
    def test_filter_repeats_and_hesitations_keeps_last_complete(self) -> None:
        segments = [
            {"segment_id": 1, "start_sec": 0.0, "end_sec": 1.2, "start_tc": "00:00:00.000", "end_tc": "00:00:01.200", "text": "Euh hum"},
            {"segment_id": 2, "start_sec": 1.5, "end_sec": 3.0, "start_tc": "00:00:01.500", "end_tc": "00:00:03.000", "text": "Donc aujourd'hui on va"},
            {"segment_id": 3, "start_sec": 3.4, "end_sec": 7.0, "start_tc": "00:00:03.400", "end_tc": "00:00:07.000", "text": "Donc aujourd'hui on va voir comment monter plus vite."},
            {"segment_id": 4, "start_sec": 9.5, "end_sec": 12.0, "start_tc": "00:00:09.500", "end_tc": "00:00:12.000", "text": "C'est une astuce simple et efficace."},
        ]
        kept, removed = filter_repeated_and_hesitation_segments(segments)
        kept_ids = [s["segment_id"] for s in kept]
        self.assertEqual(kept_ids, [3, 4])
        reasons = {r["segment_id"]: r["reason"] for r in removed}
        self.assertEqual(reasons[1], "hesitation")
        self.assertEqual(reasons[2], "repetition_or_false_start")

    def test_build_clean_derush_exports_and_extension_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "facecam_test"
            proj.mkdir()
            vid = root / "facecam.mp4"
            vid.write_bytes(b"fake")

            (proj / "project_state.json").write_text(
                json.dumps(
                    {
                        "project_id": "facecam_test",
                        "source": {"media_path": str(vid), "duration_sec": 20.0},
                        "steps": {"ingested": True, "audio_extracted": True, "transcribed": True},
                    }
                ),
                encoding="utf-8",
            )
            (proj / "audio_analysis.json").write_text(
                json.dumps({"silences": [{"start_sec": 14.0, "end_sec": 19.0}]}),
                encoding="utf-8",
            )
            (proj / "transcript_index.json").write_text(
                json.dumps(
                    {
                        "segments": [
                            {"segment_id": 1, "start_sec": 0.0, "end_sec": 2.0, "start_tc": "00:00:00.000", "end_tc": "00:00:02.000", "text": "Salut à tous"},
                            {"segment_id": 2, "start_sec": 2.1, "end_sec": 4.0, "start_tc": "00:00:02.100", "end_tc": "00:00:04.000", "text": "Salut à tous et bienvenue dans cette vidéo !"},
                            {"segment_id": 3, "start_sec": 7.0, "end_sec": 10.0, "start_tc": "00:00:07.000", "end_tc": "00:00:10.000", "text": "Première étape très importante du tutoriel."},
                            {"segment_id": 4, "start_sec": 14.2, "end_sec": 18.8, "start_tc": "00:00:14.200", "end_tc": "00:00:18.800", "text": "bruit"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            progress_events: list[int] = []
            skel = build_clean_derush(
                proj,
                {"export": {"output_dir": str(root / "exports")}},
                progress_callback=lambda pct, _m: progress_events.append(pct),
            )
            self.assertEqual(skel["derush_profile"], "speech_clean")
            self.assertEqual(skel["removed_repeats_count"], 1)
            self.assertEqual(skel["removed_silences_count"], 1)
            self.assertEqual(skel["plan_count"], 2)
            self.assertEqual(progress_events[-1], 100)

            exported = export_all(
                proj,
                {"export": {"output_dir": str(root / "exports"), "default_fps": 25}},
                formats=("json", "md", "edl", "xml"),
            )
            self.assertEqual(set(exported.keys()), {"json", "md", "edl", "xml"})
            for path in exported.values():
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)

            # Vérifie le hook d'extension (ex. futur profil gaming_action)
            skel_hook = build_clean_derush(
                proj,
                {},
                derush_profile="gaming_action",
                custom_segment_filter=lambda segs, _ctx: [s for s in segs if "tutoriel" in s["text"]],
            )
            self.assertEqual(skel_hook["derush_profile"], "gaming_action")
            self.assertEqual(skel_hook["plan_count"], 1)


if __name__ == "__main__":
    unittest.main()
