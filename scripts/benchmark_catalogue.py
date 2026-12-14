#!/usr/bin/env python3
"""List published benchmark definitions and build a full WL training YAML.

The historical target YAMLs and tuning catalogue remain immutable. The generated
WL_full.yaml is for training, not a replacement for pinned audit references.
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('WL', 'HL', 'EL', 'TL')
EXPECTED = {'WL': 314, 'HL': 52, 'EL': 55, 'TL': 51}
GPU_MODELS = {'TabPFN', 'MaskCNN', 'ResNet18', 'MLP'}


def read_config(path: Path, target: str) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if cfg['target'] != target:
        raise ValueError(f'Wrong target in {path}')
    names = [e['name'] for e in cfg['experiments']]
    if len(set(names)) != len(names):
        raise ValueError(f'Duplicate experiment names in {path}')
    return cfg


def build_catalogue(root: Path, target: str, *, verify_published=True) -> dict:
    base = read_config(root / 'configs' / f'{target}.yaml', target)
    result = deepcopy(base)
    entries = {e['name']: e for e in result['experiments']}
    if target == 'WL':
        paths = sorted((root / 'configs' / 'wl_grid').glob('*.yaml'))
        if not paths:
            raise FileNotFoundError('Missing configs/wl_grid/*.yaml')
        for path in paths:
            for exp in read_config(path, target)['experiments']:
                name = exp['name']
                if name in entries:
                    if entries[name] != exp:
                        raise ValueError(f'Conflicting definitions for {name} in {path}')
                else:
                    entries[name] = deepcopy(exp)
        result['experiments'] = list(entries.values())
    if verify_published:
        path = root / 'results' / 'summary' / 'all_results.csv'
        with path.open(encoding='utf-8-sig', newline='') as f:
            published = [r['experiment'] for r in csv.DictReader(f)
                         if r['target'] == target and r['stage'] == 'benchmark']
        if len(published) != EXPECTED[target] or len(set(published)) != len(published):
            raise ValueError(f'Unexpected published benchmark count for {target}')
        if set(entries) != set(published):
            raise ValueError(f'{target}: missing={sorted(set(published)-set(entries))}, '
                             f'extra={sorted(set(entries)-set(published))}')
    return result


def write_wl(root: Path, cfg: dict) -> Path:
    path = root / 'configs' / 'WL_full.yaml'
    if path.exists():
        # Preserve the checked-in run order when only the grid order differs.
        def canonical(config):
            return {**config, 'experiments': sorted(config['experiments'], key=lambda e: e['name'])}

        if canonical(read_config(path, 'WL')) != canonical(cfg):
            raise FileExistsError(f'{path} differs; review before replacing it')
    else:
        with path.open('x', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=TARGETS, default='WL')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'all'], default='all',
                        help='Suggested hardware assignment, not a model compatibility test')
    parser.add_argument('--model', help='Filter exact registered model or experiment-name prefix')
    parser.add_argument('--names', action='store_true', help='Print one exact experiment name per line')
    parser.add_argument('--write-wl', action='store_true', help='Generate configs/WL_full.yaml and exit')
    args = parser.parse_args()
    if args.write_wl:
        if args.target != 'WL' or args.device != 'all' or args.model or args.names:
            parser.error('--write-wl cannot be combined with filters')
        cfg = build_catalogue(ROOT, 'WL')
        print(f'{write_wl(ROOT, cfg)}: {len(cfg["experiments"])} unique experiments')
        return
    for exp in build_catalogue(ROOT, args.target)['experiments']:
        device = 'cuda' if exp['model'] in GPU_MODELS else 'cpu'
        if args.device != 'all' and args.device != device:
            continue
        if args.model and args.model not in (exp['model'], exp['name'].split('__')[0]):
            continue
        if args.names:
            print(exp['name'])
        else:
            print(f'{exp["name"]:45} {device:4} {exp["model"]:22} {exp["features"]}')


if __name__ == '__main__':
    main()
