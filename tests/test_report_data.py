import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import install_report_data as report


class ReportInstallation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "sample.tar.gz"
        with tarfile.open(self.archive, "w:gz") as tar:
            for name in report.FILES | {"../unexpected.csv"}:
                entry = tarfile.TarInfo(name)
                entry.size = 3
                tar.addfile(entry, io.BytesIO(b"row"))
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        override = patch.object(report, "SHA256", digest)
        override.start()
        self.addCleanup(override.stop)

    def test_only_expected_files_and_repeatable(self):
        root = self.root / "clone"
        for _ in range(2):
            report.install(self.archive, root)
        files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        self.assertEqual(files, report.FILES)
        self.assertFalse((self.root / "unexpected.csv").exists())

    def test_conflict_does_not_partially_install(self):
        conflict = self.root / max(report.FILES)
        conflict.parent.mkdir(parents=True)
        conflict.write_bytes(b"existing")
        with self.assertRaisesRegex(SystemExit, "Different file"):
            report.install(self.archive, self.root)
        self.assertEqual(conflict.read_bytes(), b"existing")
        self.assertFalse((self.root / min(report.FILES)).exists())

    def test_reject_changed_archive(self):
        self.archive.write_bytes(b"invalid")
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            report.install(self.archive, self.root)
        self.assertFalse((self.root / "results").exists())
