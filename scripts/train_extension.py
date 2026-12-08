"""Run only added experiments on the original development cohort, never the test set."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml
from scripts import train
from src.preprocessing.dataset import select_target_data
from src.training.registry import get_modality, get_default_params
from src.training.splits import load_splits, attach_splits

ID = 'specimen_id'


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def cohort(dev, target, experiments):
    ids = set(dev[ID])
    part = {'WL': 'thorax', 'HL': 'head', 'EL': 'head', 'TL': 'body'}[target]
    availability = []
    for exp in experiments:
        columns = train.feature_columns(target, exp['features'])
        params = get_default_params(exp['model'])
        unknown = set(exp.get('params', {})) - set(params)
        if unknown:
            raise ValueError(f"{exp['name']}: unknown parameters {unknown}")
        selected, _, _ = select_target_data(dev, target=target, feature_set=exp['features'],
            modality=get_modality(exp['model']), visual_part=part, columns=columns)
        available = set(selected[ID])
        ids &= available
        availability.append((exp['name'], available))
    return ids, availability


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', choices=['WL', 'HL', 'EL', 'TL'])
    p.add_argument('group', choices=['classic', 'hog', 'neural', 'head_hog'])
    p.add_argument('--data', type=Path, default=ROOT / 'data/processed/unified_protocol')
    p.add_argument('--output', type=Path, default=ROOT / 'results/extension')
    p.add_argument('--expected-cohort', type=Path, help='Original common_development_ids.csv (recommended)')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='disabled')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-n', type=int, default=16)
    p.add_argument('--only', nargs='+', help='Subset of new experiments in the selected group')
    p.add_argument('--check-only', action='store_true', help='Validate schema, params and cohort without fitting')
    a = p.parse_args()
    data = a.data.resolve()
    original = read_yaml(ROOT / 'configs' / f'{a.target}.yaml')
    path = ROOT / 'configs/extension' / f'{a.target}_{a.group}.yaml'
    if not path.is_file():
        p.error(f'No extension group {a.target}/{a.group}')
    extension = read_yaml(path)
    old = original['experiments']
    new = extension['experiments']
    old_names = {e['name'] for e in old}
    new_names = [e['name'] for e in new]
    if len(set(new_names)) != len(new_names) or old_names.intersection(new_names):
        raise ValueError('Duplicate experiment names or collision with original campaign')
    requested = a.only or new_names
    if not set(requested).issubset(new_names):
        p.error('--only must name extension experiments, not original models')
    splits = load_splits(data / 'splits.csv', id_column=ID)
    df = pd.read_csv(data / 'features.csv', dtype={ID: str}, low_memory=False)
    if df[ID].isna().any() or df[ID].duplicated().any() or set(df[ID]) != set(splits[ID]):
        raise ValueError('Feature and split IDs differ or are invalid')
    if {'split','fold'}.issubset(df.columns):
        pd.testing.assert_frame_equal(df.set_index(ID)[['split','fold']].sort_index(),
            splits.set_index(ID)[['split','fold']].sort_index(), check_dtype=False)
    dev = attach_splits(df, splits, id_column=ID)
    dev = dev.loc[dev['split'].eq('development')].sort_values(ID).reset_index(drop=True)
    if len(dev) != 2804 or set(dev['fold']) != set(range(5)):
        raise ValueError('Expected original 2804 development rows and five folds')
    dev = train.relocate_visual_paths(dev, data)
    reference_ids, _ = cohort(dev, a.target, old)
    reference = dev.loc[dev[ID].isin(reference_ids), [ID, 'fold']].sort_values(ID).reset_index(drop=True)
    if reference.empty or set(reference['fold']) != set(range(5)):
        raise RuntimeError('Invalid historical cohort')
    if a.expected_cohort:
        expected = pd.read_csv(a.expected_cohort, dtype={ID: str})[[ID, 'fold']].sort_values(ID).reset_index(drop=True)
        pd.testing.assert_frame_equal(reference, expected, check_dtype=False)
    else:
        print('WARNING: original cohort reconstructed from existing configs; archived IDs not supplied.', flush=True)
    extension_ids, availability = cohort(dev, a.target, new)
    if not reference_ids.issubset(extension_ids):
        for name, ids in availability:
            missing = len(reference_ids - ids)
            if missing:
                print(f'{name}: {missing} historical cohort rows missing', flush=True)
        raise RuntimeError('Extension changes the cohort. Do not compare against old scores; investigate missing features or design a separate matched-cohort experiment.')
    print(f'{a.target}/{a.group}: {len(new)} added experiments; {len(reference)} reference specimens; {len(requested)} requested', flush=True)
    if a.check_only:
        return
    # Original configs constrain eligibility only; --only prevents their training.
    config = {**original, 'job_type': 'benchmark_extension', 'wandb_group': f'extension-{a.target}-{a.group}', 'experiments': old + new}
    with tempfile.TemporaryDirectory(prefix='ant-extension-') as tmp:
        tmp = Path(tmp)
        cfg = tmp / 'combined.yaml'
        cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        ref = tmp / 'reference.csv'
        reference.to_csv(ref, index=False)
        cmd = [sys.executable, str(ROOT / 'scripts/train.py'), '--config', str(cfg), '--data', str(data),
               '--output', str(a.output.resolve() / a.group), '--device', a.device, '--wandb-mode', a.wandb_mode,
               '--expected-cohort', str(ref), '--only', *requested]
        if a.smoke:
            cmd.extend(['--smoke', '--smoke-n', str(a.smoke_n)])
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
