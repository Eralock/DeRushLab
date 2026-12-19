"""Tests de l'Étape 3 : Story Engine (fenêtres glissantes, anti-hallucination) et Exports.

Exécution :
    python -m unittest tests/test_step3.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.exporters import export_all, seconds_to_smpte
from core.ingest import atomic_write_json, load_project_state, update_project_state
from core.story_engine import STORY_SKELETON_FILENAME, build_story_skeleton
from core.transcriber import TRANSCRIPT_INDEX_FILENAME, format_timecode


def _build_simulated_long_transcript(num_segments: int = 1800, seg_dur_sec: float = 12.0) -> dict:
    """Simule ~6h de rushes (1800 segments * 12s = 21600s)."""
    themes = [
        "Accroche forte : pourquoi ce projet documentaire change la donne dès le début.",
        "Mise en contexte historique et présentation des enjeux sur le terrain.",
        "Développement : les obstacles techniques rencontrés pendant le tournage.",
        "Point culminant : la révélation décisive lors de l'expérience finale.",
        "Conclusion et ouverture vers les prochaines étapes du projet.",
    ]
    segments = []
    for idx in range(1, num_segments + 1):
        start_sec = round((idx - 1) * seg_dur_sec, 3)
        end_sec = round(idx * seg_dur_sec, 3)
        theme = themes[min(len(themes) - 1, (idx - 1) * len(themes) // num_segments)]
        segments.append(
            {
                "segment_id": idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "start_tc": format_timecode(start_sec),
                "end_tc": format_timecode(end_sec),
                "text": f"Segment {idx} - {theme}",
            }
        )
    return {
        "audio_path": "audio_16k_mono.wav",
        "model_size": "medium",
        "language": "fr",
        "completed": True,
        "segment_count": len(segments),
        "segments": segments,
    }


BASE_CONFIG = {
    "app": {"work_dir": "./projects", "output_dir": "./exports"},
    "story_engine": {
        "templates_path": str(APP_ROOT / "templates" / "story_arcs.json"),
        "default_arc": "documentary_classic",
        "target_duration_sec": 120.0,
        "min_clip_duration_sec": 2.0,
        "max_clip_duration_sec": 30.0,
        "max_segments_per_batch": 120,
        "batch_overlap_segments": 10,
    },
    "llm": {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "api_key_env": "NON_EXISTENT_TEST_KEY",
    },
    "export": {
        "output_dir": "./exports",
        "default_fps": 25,
    },
}


class TestStep3(unittest.TestCase):
    """Tests unitaires pour core/story_engine.py et core/exporters.py."""

    def test_long_transcript_preset_and_all_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            project_dir = tmp_path / "projects" / "doc_6h"
            project_dir.mkdir(parents=True)
            export_dir = tmp_path / "exports"

            transcript = _build_simulated_long_transcript(num_segments=1800, seg_dur_sec=12.0)
            atomic_write_json(project_dir / TRANSCRIPT_INDEX_FILENAME, transcript)
            update_project_state(
                project_dir,
                steps_patch={"ingested": True, "audio_extracted": True, "transcribed": True},
                section_updates={"source": {"media_path": str(tmp_path / "rush_6h.mp4")}},
            )

            skeleton = build_story_skeleton(project_dir, BASE_CONFIG, arc_id="documentary_classic")

            self.assertEqual(skeleton["mode"], "deterministic")
            self.assertGreater(skeleton["batch_count"], 10)
            self.assertGreater(skeleton["plan_count"], 0)
            self.assertTrue((project_dir / STORY_SKELETON_FILENAME).is_file())

            # Vérifie qu'aucun segment_id ou timecode n'est inventé
            seg_map = {s["segment_id"]: s for s in transcript["segments"]}
            for plan in skeleton["plans"]:
                self.assertTrue(plan["segment_ids"])
                for sid in plan["segment_ids"]:
                    self.assertIn(sid, seg_map)
                first_seg = seg_map[plan["segment_ids"][0]]
                last_seg = seg_map[plan["segment_ids"][-1]]
                self.assertEqual(plan["start_sec"], first_seg["start_sec"])
                self.assertEqual(plan["end_sec"], last_seg["end_sec"])
                self.assertEqual(plan["start_tc"], first_seg["start_tc"])
                self.assertEqual(plan["end_tc"], last_seg["end_tc"])

            state = load_project_state(project_dir)
            self.assertTrue(state["steps"].get("story_structured"))

            # Vérifie les 4 exports (.json, .md, .edl, .xml)
            exported = export_all(project_dir, BASE_CONFIG, output_dir=export_dir)
            self.assertEqual(set(exported.keys()), {"json", "md", "edl", "xml"})

            # 1. JSON
            json_data = json.loads(exported["json"].read_text(encoding="utf-8"))
            self.assertEqual(json_data["plan_count"], skeleton["plan_count"])

            # 2. Markdown
            md_text = exported["md"].read_text(encoding="utf-8")
            self.assertIn("# Pré-montage :", md_text)
            self.assertIn("## Squelette étape par étape", md_text)

            # 3. EDL (CMX 3600)
            edl_text = exported["edl"].read_text(encoding="utf-8")
            self.assertIn("TITLE:", edl_text)
            self.assertIn("FCM: NON-DROP FRAME", edl_text)
            self.assertIn("* FROM CLIP NAME: rush_6h.mp4", edl_text)
            self.assertRegex(edl_text, r"\d{2}:\d{2}:\d{2}:\d{2}")

            # 4. XML montage
            tree = ET.parse(exported["xml"])
            root = tree.getroot()
            self.assertEqual(root.tag, "xmeml")
            video_clipitems = root.findall("./sequence/media/video/track/clipitem")
            audio_clipitems = root.findall("./sequence/media/audio/track/clipitem")
            self.assertEqual(len(video_clipitems), skeleton["plan_count"])
            self.assertEqual(len(audio_clipitems), skeleton["plan_count"])
            self.assertGreater(len(root.findall(".//marker")), 0)

    def test_anti_hallucination_with_mocked_llm_and_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            project_dir = Path(tmp_dir) / "projects" / "anti_hallu"
            project_dir.mkdir(parents=True)

            transcript = _build_simulated_long_transcript(num_segments=10, seg_dur_sec=5.0)
            atomic_write_json(project_dir / TRANSCRIPT_INDEX_FILENAME, transcript)

            custom_arc = {
                "titre_projet": "Test Custom",
                "duree_cible_minutes": 1.0,
                "etapes": [
                    {
                        "ordre": 1,
                        "nom_etape": "Intro",
                        "objectif_narratif": "Ouvrir le sujet",
                        "criteres_selection": ["accroche"],
                        "part_duree_pct": 50,
                    },
                    {
                        "ordre": 2,
                        "nom_etape": "Climax",
                        "objectif_narratif": "Moment fort",
                        "criteres_selection": ["révélation"],
                        "part_duree_pct": 50,
                    },
                ],
            }

            def mock_llm_with_hallucinations(payload: dict) -> list[dict]:
                return [
                    # Valide et consécutif -> doit être fusionné (segments 1 et 2)
                    {
                        "etape_ordre": 1,
                        "segment_ids": [1, 2],
                        "score": 0.95,
                        "resume": "Ouverture propre",
                        "note_montage": "Plan d'ouverture",
                    },
                    # Segment inexistant -> doit être rejeté par le garde-fou
                    {
                        "etape_ordre": 2,
                        "segment_ids": [999999],
                        "score": 0.99,
                        "resume": "Hallucination",
                        "note_montage": "À ignorer",
                    },
                    # Étape inexistante -> doit être rejeté
                    {
                        "etape_ordre": 99,
                        "segment_ids": [3],
                        "score": 0.90,
                        "resume": "Étape invalide",
                        "note_montage": "À ignorer",
                    },
                ]

            skeleton = build_story_skeleton(
                project_dir,
                BASE_CONFIG,
                story_arc=custom_arc,
                llm_client=mock_llm_with_hallucinations,
            )

            self.assertEqual(skeleton["mode"], "llm")
            self.assertEqual(skeleton["plan_count"], 1)
            plan = skeleton["plans"][0]
            self.assertEqual(plan["segment_ids"], [1, 2])
            self.assertEqual(plan["start_sec"], 0.0)
            self.assertEqual(plan["end_sec"], 10.0)
            self.assertEqual(plan["start_tc"], "00:00:00.000")
            self.assertEqual(plan["end_tc"], "00:00:10.000")

            # L'étape 2 (Climax) n'a aucun plan valide -> une alerte doit être générée
            self.assertTrue(any("Climax" in alerte for alerte in skeleton["alertes"]))

    def test_smpte_timecode_conversion(self) -> None:
        self.assertEqual(seconds_to_smpte(0.0, 25), "00:00:00:00")
        self.assertEqual(seconds_to_smpte(61.48, 25), "00:01:01:12")
        self.assertEqual(seconds_to_smpte(1.5, 30), "00:00:01:15")


if __name__ == "__main__":
    unittest.main()
