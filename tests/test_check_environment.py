"""Offline checks for existing-environment setup."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import check_environment as env


class EnvironmentTests(unittest.TestCase):
    def test_cuda_build_and_version_mismatch(self):
        requirements = [env.Requirement(s) for s in ("torch==2.7.0", "numpy==1.26.4", "pyefd")]
        missing, mismatches = env.inspect(requirements, {"torch": "2.7.0+cu128", "numpy": "2.2.6"})
        self.assertEqual(missing, requirements[2:])
        self.assertEqual(mismatches, requirements[1:2])

    @patch.object(env.subprocess, "run")
    def test_backend_choice_is_manual(self, run):
        for name in env.TORCH:
            with self.assertRaises(ValueError):
                env.install_missing([env.Requirement(name)], {})
        with self.assertRaises(ValueError):
            env.install_missing([env.Requirement("opencv-python-headless")], {"opencv-python": "4.11"})
        run.assert_not_called()

    @patch.object(env.subprocess, "run")
    def test_replacement_is_rejected_before_install(self, run):
        def dry_run(cmd, check):
            self.assertIn("--dry-run", cmd)
            path = Path(cmd[cmd.index("--report") + 1])
            path.write_text(json.dumps({"install": [
                {"metadata": {"name": "NumPy", "version": "2.0.0"}}
            ]}), encoding="utf8")
        run.side_effect = dry_run
        with self.assertRaises(ValueError):
            env.install_missing([env.Requirement("pyefd")], {"numpy": "1.26.4"})
        run.assert_called_once()
