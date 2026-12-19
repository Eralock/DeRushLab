"""Tests de régression pour l'export XML (<xmeml>) et le squelette multi-rushs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.exporters import export_xml
from core.story_engine import build_multi_project_story_skeleton


def _write_fake_project(root: Path, project_id: str, media_path: str, texts: list[str]) -> Path:
    p_dir = root / project_id
    p_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "project_id": project_id,
        "project_dir": str(p_dir),
        "source": {
            "media_path": media_path,
            "duration_sec": float(len(texts) * 6),
            "width": 1920,
            "height": 1080,
        },
        "steps": {"ingested": True, "audio_extracted": True, "transcribed": True},
    }
    (p_dir / "project_state.json").write_text(json.dumps(state), encoding="utf-8")

    segments = []
    for idx, txt in enumerate(texts, start=1):
        start = float((idx - 1) * 6)
        end = start + 5.0
        segments.append(
            {
                "segment_id": idx,
                "start_sec": start,
                "end_sec": end,
                "start_tc": f"00:00:{int(start):02d}.000",
                "end_tc": f"00:00:{int(end):02d}.000",
                "text": txt,
            }
        )
    transcript = {"project_id": project_id, "segment_count": len(segments), "segments": segments}
    (p_dir / "transcript_index.json").write_text(json.dumps(transcript), encoding="utf-8")
    return p_dir


class TestXmlAndMultiRush(unittest.TestCase):
    def test_multi_rush_skeleton_and_xml_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rush_a = root / "rush_a.mp4"
            rush_b = root / "rush_b.mp4"
            rush_a.write_bytes(b"a")
            rush_b.write_bytes(b"b")

            proj_a = _write_fake_project(
                root,
                "proj_a",
                str(rush_a),
                [
                    "Bienvenue dans cette grande aventure exceptionnelle",
                    "Le problème principal que nous allons résoudre",
                    "Une découverte clé qui change tout",
                ],
            )
            proj_b = _write_fake_project(
                root,
                "proj_b",
                str(rush_b),
                [
                    "Deuxième point de vue très important sur le terrain",
                    "Attention à ce rebondissement inattendu",
                    "Conclusion finale et merci à tous",
                ],
            )

            arc = {
                "arc_id": "test_arc",
                "titre_projet": "Test Multi Rush",
                "duree_cible_minutes": 1.0,
                "etapes": [
                    {
                        "ordre": 1,
                        "nom_etape": "Intro",
                        "objectif_narratif": "Ouvrir le sujet",
                        "criteres_selection": "bienvenue aventure",
                        "part_duree_pct": 50,
                    },
                    {
                        "ordre": 2,
                        "nom_etape": "Conclusion",
                        "objectif_narratif": "Conclure",
                        "criteres_selection": "conclusion finale",
                        "part_duree_pct": 50,
                    },
                ],
            }

            skeleton = build_multi_project_story_skeleton(
                [proj_a, proj_b],
                {
                    "story_engine": {"min_clip_duration_sec": 2.0, "max_clip_duration_sec": 15.0},
                    "llm": {"api_key": "", "api_key_env": "__DISABLED_FOR_TEST__"},
                },
                story_arc=arc,
            )

            source_ids = {p.get("source_project_id") for p in skeleton["plans"]}
            self.assertEqual(len(skeleton["source_projects"]), 2)
            self.assertIn("proj_a", source_ids)
            self.assertIn("proj_b", source_ids)

            xml_out = root / "timeline.xml"
            state_b = json.loads((proj_b / "project_state.json").read_text(encoding="utf-8"))
            export_xml(skeleton, state_b, xml_out, fps=25.0)

            raw_text = xml_out.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE xmeml>", raw_text)

            tree = ET.parse(xml_out)
            xroot = tree.getroot()
            self.assertEqual(xroot.tag, "xmeml")

            video_clips = xroot.findall("./sequence/media/video/track/clipitem")
            audio_clips = xroot.findall("./sequence/media/audio/track/clipitem")
            self.assertEqual(len(video_clips), len(skeleton["plans"]))
            self.assertEqual(len(audio_clips), len(skeleton["plans"]))

            # Chaque clip vidéo a un <rate> et les pathurls couvrent bien rush_a et rush_b
            self.assertTrue(all(c.find("rate") is not None for c in video_clips))
            pathurls = [el.text for el in xroot.findall(".//file/pathurl") if el.text]
            self.assertTrue(any("rush_a.mp4" in u for u in pathurls))
            self.assertTrue(any("rush_b.mp4" in u for u in pathurls))
            # Déduplication des définitions <file id="..."> : une seule définition avec pathurl par fichier
            self.assertEqual(len(pathurls), 2)


if __name__ == "__main__":
    unittest.main()
