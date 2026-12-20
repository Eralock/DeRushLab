"""Tests unitaires pour core/local_llm.py et le throttling RPM de story_engine.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.local_llm import (
    LOCAL_MODELS,
    LocalLlamaServer,
    _pick_llama_release_asset,
    download_llama_server,
    download_model,
    get_model_path,
    recommend_local_model,
)
from core.story_engine import LLM_PROVIDERS, _resolve_batch_delay_sec, _resolve_llm_settings


class _FakeBinaryResp:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "_FakeBinaryResp":
        return self

    def __exit__(self, *_args: object) -> None:
        pass


class TestLocalLLM(unittest.TestCase):
    def test_recommend_local_model(self) -> None:
        self.assertEqual(recommend_local_model({"ram_gb": 8, "has_nvidia_gpu": False, "gpus": []}), "llama-3.2-3b")
        self.assertEqual(
            recommend_local_model({"ram_gb": 16, "has_nvidia_gpu": True, "gpus": [{"vram_gb": 6}]}),
            "qwen-2.5-7b",
        )
        self.assertEqual(
            recommend_local_model({"ram_gb": 16, "has_nvidia_gpu": True, "gpus": [{"vram_gb": 8}]}),
            "llama-3.1-8b",
        )
        self.assertEqual(
            recommend_local_model({"ram_gb": 32, "has_nvidia_gpu": True, "gpus": [{"vram_gb": 12}]}),
            "qwen-2.5-14b",
        )

    def test_download_model_mocked_and_path(self) -> None:
        payload = b"GGUF" + b"x" * 2048
        events: list[tuple[int, int]] = []
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            expected = get_model_path("llama-3.2-3b", base)
            self.assertEqual(expected.name, LOCAL_MODELS["llama-3.2-3b"]["filename"])
            with patch("urllib.request.urlopen", return_value=_FakeBinaryResp(payload)):
                out = download_model(
                    "llama-3.2-3b",
                    base_dir=base,
                    progress_callback=lambda d, t: events.append((d, t)),
                )
            self.assertEqual(out, expected)
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes(), payload)
            self.assertEqual(events[-1], (len(payload), len(payload)))

    def test_local_server_missing_files_and_preset(self) -> None:
        srv = LocalLlamaServer(Path("/nonexistent/llama-server.exe"), port=8099)
        self.assertEqual(srv.base_url, "http://127.0.0.1:8099/v1")
        with self.assertRaises(FileNotFoundError):
            srv.start(Path("/nonexistent/model.gguf"))

        self.assertIn("local", LLM_PROVIDERS)
        base_url, model, _ = _resolve_llm_settings({"provider": "local"})
        self.assertEqual(base_url, "http://127.0.0.1:8088/v1")
        self.assertEqual(model, "qwen-2.5-7b")

    def test_batch_delay_defaults(self) -> None:
        self.assertEqual(_resolve_batch_delay_sec({"provider": "gemini"}), 2.5)
        self.assertEqual(_resolve_batch_delay_sec({"provider": "groq"}), 0.5)
        self.assertEqual(_resolve_batch_delay_sec({"provider": "local"}), 0.0)
        self.assertEqual(_resolve_batch_delay_sec({"provider": "gemini", "batch_delay_sec": 0.0}), 0.0)

    def test_pick_and_download_llama_server_mocked(self) -> None:
        assets = [
            {"name": "llama-b1234-bin-win-cpu-x64.zip", "browser_download_url": "https://example.com/cpu.zip"},
            {"name": "llama-b1234-bin-win-vulkan-x64.zip", "browser_download_url": "https://example.com/vulkan.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.com/cudart.zip"},
        ]
        name_gpu, url_gpu = _pick_llama_release_asset(assets, prefer_gpu=True)
        self.assertEqual(name_gpu, "llama-b1234-bin-win-vulkan-x64.zip")
        self.assertEqual(url_gpu, "https://example.com/vulkan.zip")
        name_cpu, _ = _pick_llama_release_asset(assets, prefer_gpu=False)
        self.assertEqual(name_cpu, "llama-b1234-bin-win-cpu-x64.zip")

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("bin/llama-server.exe", b"EXE")
            zf.writestr("bin/ggml.dll", b"DLL")
        release_bytes = json.dumps({"assets": assets}).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch(
                "urllib.request.urlopen",
                side_effect=[_FakeBinaryResp(release_bytes), _FakeBinaryResp(zip_buf.getvalue())],
            ):
                exe_path = download_llama_server(base_dir=base, prefer_gpu=True)
            self.assertTrue(exe_path.is_file())
            self.assertEqual(exe_path.name, "llama-server.exe")
            self.assertTrue((base / "ggml.dll").is_file())


if __name__ == "__main__":
    unittest.main()
