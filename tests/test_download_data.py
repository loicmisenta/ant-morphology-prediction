"""Offline checks of the dataset installer. No credentials or real data required."""

import hashlib
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from scripts import download_data as installer


class InstallerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.raw = self.base / "Morphology_raw.zip"
        self.processed = self.base / "Morphology_processed.zip"
        with zipfile.ZipFile(self.raw, "w") as z:
            z.writestr("images/original/example.jpg", b"photo")
        with zipfile.ZipFile(self.processed, "w") as z:
            z.writestr("unified_protocol/features.csv", b"features")
        hashes = {
            "raw": hashlib.sha256(self.raw.read_bytes()).hexdigest(),
            "processed": hashlib.sha256(self.processed.read_bytes()).hexdigest(),
        }
        for mock in (
            patch.object(installer, "ROOT", self.repo),
            patch.object(installer, "SHA256", hashes),
            patch.dict(os.environ, ZENODO_SHARE_LINK="", SCRATCH=str(self.base)),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_previous_version_link_and_models(self):
        (self.repo / ".env").write_text(
            "ZENODO_SHARE_LINK=https://zenodo.org/records/25185864?token=test-only"
        )
        self.assertEqual(installer.share_token(), "test-only")
        models = self.base / "ant_trained_models.zip"
        with zipfile.ZipFile(models, "w") as z:
            z.writestr("final.yaml", "targets: []")
        installer.SHA256["models"] = hashlib.sha256(models.read_bytes()).hexdigest()
        installer.install("local", None, self.base, list(installer.TARGETS))
        self.assertTrue((self.repo / "data/trained_models/final.yaml").is_file())

    def test_scratch_link_and_repeat(self):
        installer.install("izar", None, self.base, ["raw", "processed"])
        data = self.repo / "data"
        self.assertEqual(
            data.resolve(), (self.base / "ant-morphology-prediction/data").resolve()
        )
        self.assertEqual(
            (data / "Morphology/images/original/example.jpg").read_bytes(), b"photo"
        )
        self.assertEqual(
            (data / "processed/unified_protocol/features.csv").read_bytes(), b"features"
        )
        installer.install("izar", None, None, ["raw", "processed"])

    def test_custom_drive(self):
        drive = self.base / "other drive"
        installer.install("local", drive, self.base, ["processed"])
        self.assertTrue((self.repo / "data").samefile(drive))

    def test_reject_existing_directory(self):
        (self.repo / "data").mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            installer.install("izar", None, self.base, ["raw"])

    def test_bad_checksum_leaves_no_dataset(self):
        self.raw.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            installer.install("local", None, self.base, ["raw"])
        self.assertEqual(list((self.repo / "data").iterdir()), [])

    @patch("requests.Session")
    def test_private_download(self, session):
        (self.repo / ".env").write_text(
            f'ZENODO_SHARE_LINK="{installer.BASE}?token=test-only"'
        )
        page, archive = MagicMock(), MagicMock()
        archive.status_code = 200
        archive.headers = {"Content-Type": "application/zip"}
        archive.iter_content.return_value = [self.processed.read_bytes()]
        get = session.return_value.__enter__.return_value.get
        for response in (page, archive):
            response.__enter__.return_value = response
        get.side_effect = [page, archive]
        installer.install("local", None, None, ["processed"])
        self.assertEqual(get.call_args_list[0].kwargs["params"], {"token": "test-only"})
        self.assertTrue(
            (self.repo / "data/processed/unified_protocol/features.csv").is_file()
        )

    @patch("requests.Session")
    def test_network_error_redacted(self, session):
        session.return_value.__enter__.return_value.get.side_effect = (
            requests.ConnectionError("private-value")
        )
        with self.assertRaises(ValueError) as error:
            installer.download(self.raw, "private-value")
        self.assertNotIn("private-value", str(error.exception))

    def test_reject_public_or_unrelated_link(self):
        for url in [
            installer.BASE,
            "https://example.org/records/25185864?token=example",
        ]:
            os.environ["ZENODO_SHARE_LINK"] = url
            with self.assertRaises(ValueError):
                installer.share_token()
