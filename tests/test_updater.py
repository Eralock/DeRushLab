"""Tests unitaires pour core/updater.py (vérification et téléchargement GitHub)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.updater import (
    check_latest_release,
    download_update_installer,
    get_changelog_for_version,
    is_newer_version,
    load_user_prefs,
    parse_version_tuple,
    save_user_prefs,
    select_installer_asset,
)


class _FakeResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(body)
        self.headers = headers or {}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        pass


class TestUpdater(unittest.TestCase):
    def test_version_comparison(self) -> None:
        self.assertEqual(parse_version_tuple("v0.2.3"), (0, 2, 3))
        self.assertTrue(is_newer_version("v0.2.4", "0.2.3"))
        self.assertTrue(is_newer_version("0.2.10", "0.2.3"))
        self.assertFalse(is_newer_version("v0.2.3", "0.2.3"))
        self.assertFalse(is_newer_version("0.2.2", "0.2.3"))

    def test_select_installer_asset_prefers_update_exe(self) -> None:
        assets = [
            {"name": "notes.txt", "browser_download_url": "https://example.com/notes.txt", "size": 10},
            {"name": "DeRushLab_Setup.exe", "browser_download_url": "https://example.com/setup.exe", "size": 200},
            {"name": "DeRushLab_Update_maj_011.exe", "browser_download_url": "https://example.com/update.exe", "size": 300},
        ]
        name, url, size = select_installer_asset(assets)
        self.assertEqual(name, "DeRushLab_Update_maj_011.exe")
        self.assertEqual(url, "https://example.com/update.exe")
        self.assertEqual(size, 300)

    def test_check_latest_release_mocked(self) -> None:
        payload = {
            "tag_name": "v0.2.4",
            "name": "DeRushLab v0.2.4",
            "body": "Améliorations diverses",
            "html_url": "https://github.com/Eralock/DeRushLab/releases/tag/v0.2.4",
            "assets": [
                {
                    "name": "DeRushLab_Update_maj_011.exe",
                    "browser_download_url": "https://github.com/Eralock/DeRushLab/releases/download/v0.2.4/DeRushLab_Update_maj_011.exe",
                    "size": 123456,
                }
            ],
        }
        fake_resp = _FakeResponse(json.dumps(payload).encode("utf-8"))
        with patch("urllib.request.urlopen", return_value=fake_resp):
            info = check_latest_release("0.2.3")
        self.assertTrue(info.update_available)
        self.assertEqual(info.version, "0.2.4")
        self.assertEqual(info.asset_name, "DeRushLab_Update_maj_011.exe")
        self.assertEqual(info.asset_size, 123456)

    def test_download_update_installer_and_cancel(self) -> None:
        data = b"MZ" + b"0" * 1024
        progress_calls: list[tuple[int, int]] = []
        with tempfile.TemporaryDirectory() as tmp:
            dest_dir = Path(tmp)
            fake_resp = _FakeResponse(data, {"Content-Length": str(len(data))})
            with patch("urllib.request.urlopen", return_value=fake_resp):
                out = download_update_installer(
                    "https://example.com/DeRushLab_Update.exe",
                    "DeRushLab_Update.exe",
                    dest_dir=dest_dir,
                    progress_callback=lambda d, t: progress_calls.append((d, t)),
                )
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes(), data)
            self.assertTrue(progress_calls)
            self.assertEqual(progress_calls[-1], (len(data), len(data)))

            cancel = threading.Event()
            cancel.set()
            fake_resp2 = _FakeResponse(data, {"Content-Length": str(len(data))})
            with patch("urllib.request.urlopen", return_value=fake_resp2):
                with self.assertRaises(RuntimeError):
                    download_update_installer(
                        "https://example.com/DeRushLab_Update.exe",
                        "Cancelled.exe",
                        dest_dir=dest_dir,
                        cancel_event=cancel,
                    )
            self.assertFalse((dest_dir / "Cancelled.exe.part").exists())

    def test_user_prefs_and_changelog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefs_file = Path(tmp) / "user_prefs.json"
            self.assertEqual(load_user_prefs(prefs_file), {})
            save_user_prefs({"last_seen_version": "0.2.6", "font_size": "large"}, prefs_file)
            loaded = load_user_prefs(prefs_file)
            self.assertEqual(loaded["last_seen_version"], "0.2.6")
            self.assertEqual(loaded["font_size"], "large")

        built_in = get_changelog_for_version("0.2.7")
        self.assertIn("police", built_in.lower())
        custom = get_changelog_for_version("9.9.9", "Correctif personnalisé")
        self.assertEqual(custom, "Correctif personnalisé")


if __name__ == "__main__":
    unittest.main()
