"""Tests unitaires mockés pour les fournisseurs LLM (Gemini / Groq / OpenAI) et list_available_models."""

from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.story_engine import (
    LLM_PROVIDERS,
    StoryEngineError,
    _call_openai_compatible_llm,
    _resolve_llm_settings,
    list_available_models,
)


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *_args: object) -> None:
        pass


class TestStoryLLM(unittest.TestCase):
    def test_providers_presets(self) -> None:
        self.assertIn("gemini", LLM_PROVIDERS)
        self.assertIn("groq", LLM_PROVIDERS)
        self.assertIn("openai", LLM_PROVIDERS)
        self.assertEqual(LLM_PROVIDERS["gemini"]["default_model"], "gemini-2.5-flash")
        self.assertEqual(
            LLM_PROVIDERS["gemini"]["default_models"],
            ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"],
        )
        self.assertEqual(LLM_PROVIDERS["groq"]["default_model"], "llama-3.3-70b-versatile")
        self.assertEqual(
            LLM_PROVIDERS["groq"]["default_models"],
            ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        )
        self.assertEqual(LLM_PROVIDERS["openai"]["default_model"], "gpt-4o-mini")
        self.assertEqual(
            LLM_PROVIDERS["openai"]["default_models"],
            ["gpt-4o-mini", "gpt-4o"],
        )

    def test_resolve_llm_settings_reads_api_key_from_config(self) -> None:
        base_url, model, api_key = _resolve_llm_settings(
            {"provider": "groq", "api_key": "gsk_test_123"}
        )
        self.assertEqual(base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(model, "llama-3.3-70b-versatile")
        self.assertEqual(api_key, "gsk_test_123")

    def test_list_available_models_mocked_and_fallback(self) -> None:
        # Clé vide -> fallback sur les modèles par défaut
        self.assertEqual(
            list_available_models("gemini", ""),
            ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"],
        )

        # Réponse mockée Gemini avec modèles parasites (preview, latest, audio, imagen, etc.) + cap max 3
        fake = _FakeResp(
            {
                "data": [
                    {"id": "models/text-embedding-004"},
                    {"id": "models/imagen-3.0-generate-002"},
                    {"id": "models/veo-2.0-generate-001"},
                    {"id": "models/gemini-2.5-flash-tts"},
                    {"id": "models/gemini-2.5-flash-live"},
                    {"id": "models/gemini-2.5-flash-image"},
                    {"id": "models/gemini-2.5-flash-preview-05-20"},
                    {"id": "models/gemini-flash-latest"},
                    {"id": "models/gemini-2.5-pro"},
                    {"id": "models/gemini-2.5-flash-lite"},
                    {"id": "models/gemini-2.5-flash"},
                    {"id": "models/gemini-2.0-flash"},
                    {"id": "models/gemini-1.5-pro"},
                ]
            }
        )
        with patch("urllib.request.urlopen", return_value=fake) as mock_open:
            models = list_available_models("gemini", "AIza_fake_key")
        self.assertEqual(
            models,
            ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"],
        )
        for bad in (
            "text-embedding-004",
            "imagen-3.0-generate-002",
            "veo-2.0-generate-001",
            "gemini-2.5-flash-tts",
            "gemini-2.5-flash-live",
            "gemini-2.5-flash-image",
            "gemini-2.5-flash-preview-05-20",
            "gemini-flash-latest",
        ):
            self.assertNotIn(bad, models)
        req = mock_open.call_args[0][0]
        self.assertTrue(req.full_url.endswith("/openai/models"))
        self.assertEqual(req.get_header("Authorization"), "Bearer AIza_fake_key")

        # Filtrage Groq : exclut whisper et guard
        fake_groq = _FakeResp(
            {
                "data": [
                    {"id": "whisper-large-v3"},
                    {"id": "llama-guard-3-8b"},
                    {"id": "llama-3.1-8b-instant"},
                    {"id": "llama-3.3-70b-versatile"},
                ]
            }
        )
        with patch("urllib.request.urlopen", return_value=fake_groq):
            g_models = list_available_models("groq", "gsk_fake_key")
        self.assertEqual(g_models, ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"])

        # Erreur réseau -> fallback sans crash
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            self.assertEqual(
                list_available_models("groq", "gsk_fake"),
                ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            )

    def test_call_llm_prompt_and_http_errors(self) -> None:
        captured: dict = {}

        def _fake_urlopen(req, timeout=60):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "selections": [
                                            {
                                                "etape_ordre": 1,
                                                "segment_ids": [1, 2],
                                                "score": 0.9,
                                                "resume": "Moment fort",
                                                "note_montage": "Lance l'intrigue",
                                            }
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            )

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            res = _call_openai_compatible_llm(
                {"segments": [{"segment_id": 1, "text": "test"}], "etapes": []},
                {"provider": "gemini", "api_key": "AIza_test"},
                "AIza_test",
            )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["segment_ids"], [1, 2])
        sys_prompt = captured["body"]["messages"][0]["content"]
        self.assertIn("chef monteur", sys_prompt.lower())
        self.assertIn("temps morts", sys_prompt.lower())
        self.assertIn("consécutifs", sys_prompt.lower())

        # HTTP 401 -> message clair clé invalide
        err_401 = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b"invalid key"),
        )
        with patch("urllib.request.urlopen", side_effect=err_401):
            with self.assertRaises(StoryEngineError) as ctx:
                _call_openai_compatible_llm({}, {"provider": "groq"}, "bad_key")
        self.assertIn("invalide", str(ctx.exception).lower())

        # HTTP 429 -> message clair quota dépassé
        err_429 = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            429,
            "Too Many Requests",
            {},
            io.BytesIO(b"quota exceeded"),
        )
        with patch("urllib.request.urlopen", side_effect=err_429):
            with self.assertRaises(StoryEngineError) as ctx:
                _call_openai_compatible_llm({}, {"provider": "groq"}, "ok_key")
        self.assertIn("quota", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
