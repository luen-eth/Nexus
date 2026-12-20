"""Offline regression tests for the Windows web installer."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import online_install


class WebSetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name)
        self.dest = self.stage / "installed"
        self.dest.mkdir()
        self.app = self.dest / "nexus.exe"
        self.app.write_bytes(b"existing")
        (self.stage / "core").mkdir()
        (self.stage / "core/nexus.exe").write_bytes(b"new")

    def test_unverified_download_rejected(self):
        response = io.BytesIO(b"bad")
        response.url = "https://example.invalid/runtime.zip"
        asset = dict(url=response.url, size=3, sha256="0" * 64)
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                online_install.download(asset, self.stage)

    def test_copy_failure_restores_previous_install(self):
        files = {Path("nexus.exe"): self.stage / "core/nexus.exe",
                 Path("absent"): self.stage / "missing"}
        with self.assertRaises(FileNotFoundError):
            online_install.commit(self.dest, files, self.stage / "backup")
        self.assertEqual(self.app.read_bytes(), b"existing")

    def test_device_selection_and_verified_reuse(self):
        for cuda in (False, True):
            with self.subTest(cuda=cuda):
                groups = {"common": [], "cpu": [], "cuda": []}
                key = "cuda" if cuda else "cpu"
                data = key.encode()
                archive = self.stage / (key + ".zip")
                with ZipFile(archive, "w") as z:
                    z.writestr("engine", data)
                groups[key].append(dict(
                    url="https://example.invalid/" + archive.name,
                    size=archive.stat().st_size,
                    sha256=online_install.digest(archive),
                    files={"llama/engine": ["engine", len(data), hashlib.sha256(data).hexdigest()]}))
                (self.stage / "plan.json").write_text(json.dumps(groups))
                with patch.object(online_install, "has_cuda", return_value=cuda):
                    online_install.install(self.stage, self.dest)
                    self.assertEqual((self.dest / "llama/engine").read_bytes(), data)
                    archive.unlink()
                    with patch.object(online_install, "download", side_effect=AssertionError):
                        online_install.install(self.stage, self.dest)


if __name__ == "__main__":
    unittest.main()
