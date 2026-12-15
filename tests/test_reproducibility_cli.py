"""Small tests for catalogue assembly; no research data or GPU required."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import benchmark_catalogue as catalogue
import tune


def entry(name, model='SVR'):
    return {'name': name, 'model': model, 'features': 'LF', 'cleaning': 'raw'}


class CatalogueTests(unittest.TestCase):
    def test_tuning_catalogues_without_git(self):
        with patch.object(tune.subprocess, 'check_output', side_effect=FileNotFoundError):
            for target, count in {'WL': 22, 'HL': 19, 'EL': 17, 'TL': 17}.items():
                with self.subTest(target=target):
                    original, active = tune.catalogue(target)
                    self.assertEqual(original['target'], target)
                    self.assertEqual(len(original['experiments']), count)
                    self.assertEqual(active[:count], original['experiments'])

    def test_tuning_without_campaign_archives(self):
        for selector in (["--target", "EL", "--model", "SVR__LF__raw"], ["--index", "0"]):
            with patch.object(sys, "argv", ["tune.py", *selector, "--limit", "1"]), \
                    patch.object(tune, "run_experiment") as run:
                tune.main()
                self.assertIsNone(run.call_args.args[-2])
                self.assertEqual(len(run.call_args.args[3]), 1)

    def test_explicit_reference_requires_archive(self):
        args = ["tune.py", "--target", "HL", "--model", "SVR__LF__raw",
                "--reference-root", str(self.root), "--dry-run"]
        with patch.object(sys, "argv", args), self.assertRaises(FileNotFoundError):
            tune.main()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'configs/wl_grid').mkdir(parents=True)
        (self.root / 'results/summary').mkdir(parents=True)

    def config(self, path, entries):
        (self.root / path).write_text(yaml.safe_dump({'target': 'WL', 'experiments': entries}), encoding='utf-8')

    def summary(self, names):
        with (self.root / 'results/summary/all_results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['target', 'stage', 'experiment'])
            writer.writeheader()
            writer.writerows({'target': 'WL', 'stage': 'benchmark', 'experiment': name} for name in names)

    def test_merge_deduplicate_and_preserve_order(self):
        a, b, c = entry('A'), entry('B'), entry('C', 'TabPFN')
        self.config('configs/WL.yaml', [a, b])
        self.config('configs/wl_grid/tabpfn.yaml', [b, c])
        self.summary(['A', 'B', 'C'])
        with patch.dict(catalogue.EXPECTED, {'WL': 3}):
            result = catalogue.build_catalogue(self.root, 'WL')
        self.assertEqual(result['experiments'], [a, b, c])
        path = catalogue.write_wl(self.root, result)
        self.assertEqual(catalogue.write_wl(self.root, result), path)
        reversed_grid = {**result, 'experiments': [c, b, a]}
        self.assertEqual(catalogue.write_wl(self.root, reversed_grid), path)
        with self.assertRaises(FileExistsError):
            catalogue.write_wl(self.root, {**result, 'experiments': [a, b, dict(c, params={'seed': 7})]})
        self.assertEqual(yaml.safe_load(path.read_text()), result)
        with self.assertRaises(FileExistsError):
            catalogue.write_wl(self.root, {'target': 'WL', 'experiments': [a]})

    def test_conflict_is_rejected(self):
        self.config('configs/WL.yaml', [entry('A')])
        self.config('configs/wl_grid/duplicate.yaml', [entry('A', 'TabPFN')])
        with self.assertRaisesRegex(ValueError, 'Conflicting definitions'):
            catalogue.build_catalogue(self.root, 'WL', verify_published=False)

    def test_missing_published_definition_is_rejected(self):
        self.config('configs/WL.yaml', [entry('A')])
        self.config('configs/wl_grid/extra.yaml', [entry('B')])
        self.summary(['A', 'C'])
        with patch.dict(catalogue.EXPECTED, {'WL': 2}), self.assertRaisesRegex(ValueError, 'missing='):
            catalogue.build_catalogue(self.root, 'WL')


if __name__ == '__main__':
    unittest.main()
