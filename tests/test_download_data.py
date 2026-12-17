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

    def test_offline_models_and_artifacts(self):
        (self.repo / ".env").write_text(
            "ZENODO_SHARE_LINK=https://zenodo.org/records/12345?token=test-only"
        )
        self.assertEqual(installer.share_credentials(), ("12345", "test-only"))
        models = self.base / "ant_trained_models.zip"
        with zipfile.ZipFile(models, "w") as z:
            z.writestr("final.yaml", "targets: []")
        installer.SHA256["models"] = hashlib.sha256(models.read_bytes()).hexdigest()
        archive = self.base / installer.ARTIFACTS
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("final/comparison.csv", "target,MAE")
        installer.SHA256["artifacts"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        installer.install("local", None, self.base, list(installer.TARGETS))
        self.assertTrue((self.repo / "data/trained_models/final.yaml").is_file())
        self.assertTrue((self.repo / "data/experiment_artifacts/final/comparison.csv").is_file())
        installer.install("local", None, None, ["artifacts"])

    def test_missing_artifacts(self):
        installer.install("local", None, self.base, ["processed", "artifacts"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            installer.install("local", None, self.base, ["artifacts"])

    @patch.object(installer, "download")
    def test_artifacts_use_link_record(self, download):
        os.environ["ZENODO_SHARE_LINK"] = "https://zenodo.org/records/12345?token=test-only"
        archive = self.base / installer.ARTIFACTS
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("cluster/example", "reference")
        installer.SHA256["artifacts"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        download.side_effect = lambda dest, record, token: dest.write_bytes(archive.read_bytes())
        installer.install("izar", None, None, ["artifacts"])
        self.assertEqual(download.call_args.args[1:], ("12345", "test-only"))
        self.assertTrue((self.repo / "data/experiment_artifacts/cluster/example").is_file())

    @patch("requests.get")
    def test_arbitrary_record_needs_no_metadata_request(self, get):
        for path in ("records/987654321", "record/987654321/"):
            os.environ["ZENODO_SHARE_LINK"] = f"https://zenodo.org/{path}?x=1&token=a%2Bb"
            self.assertEqual(installer.share_credentials(), ("987654321", "a+b"))
        get.assert_not_called()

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
            'ZENODO_SHARE_LINK="https://zenodo.org/records/456?token=test-only"'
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
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            "https://zenodo.org/records/456",
            "https://zenodo.org/records/456/files/Morphology_processed.zip?download=1",
        ])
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
            installer.download(self.raw, "123", "private-value")
        self.assertNotIn("private-value", str(error.exception))

    def test_reject_public_or_unrelated_link(self):
        for url in [
            "https://zenodo.org/records/123",
            "https://zenodo.org/records/xyz?token=example",
            "https://zenodo.org/records/123/files?token=example",
            "https://zenodo.org/records/123?token=example&token=",
            "http://zenodo.org/records/123?token=example",
            "https://example.org/records/12345?token=example",
        ]:
            os.environ["ZENODO_SHARE_LINK"] = url
            with self.assertRaises(ValueError):
                installer.share_credentials()
