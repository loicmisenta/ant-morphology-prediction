"""Historical generator for the original 104-entry WL benchmark only.

The grid is already included. Use scripts/benchmark_catalogue.py --write-wl
to assemble the current 314-entry WL training catalogue.
"""
import argparse
from pathlib import Path
from copy import deepcopy
import csv
import yaml

ROOT = Path.cwd()
SOURCE = ROOT / 'configs/WL.yaml'
SUMMARY = ROOT / 'results/summary/WL.csv'
OUT = ROOT / 'configs/wl_grid'
GEOM = ['SIZES', 'L', 'LF', 'PROJECTED']
FEATURES = GEOM + ['EFD', 'EFD_SIZES', 'EFD_L', 'EFD_LF', 'HOG', 'HOG_SIZES', 'HOG_L', 'HOG_LF', 'EFD_HOG', 'EFD_HOG_SIZES', 'EFD_HOG_LF']
BASELINES = {'Median','MajorAxis','Feret','ProjectedLength','SumLengths'}
GPU = {'TabPFN','MaskCNN','ResNet18','ResNet18Frozen','MLP'}

def main():
    cfg = yaml.safe_load(SOURCE.read_text(encoding='utf-8'))
    assert cfg['target'] == 'WL'
    experiments = cfg['experiments']
    by_name = {e['name']: e for e in experiments}
    assert len(by_name) == len(experiments) == 104, 'Unexpected original WL config; review before proceeding.'
    with SUMMARY.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['stage']=='benchmark']
    assert len(rows)==104 and {r['experiment'] for r in rows}==set(by_name), 'Original benchmark/config mismatch.'
    raw = [r for r in rows if r['cleaning']=='raw' and r['experiment'].split('__')[0] not in BASELINES]
    assert len(raw)==54
    variants = sorted({r['experiment'].split('__')[0] for r in raw})
    assert len(variants)==22
    best = min(float(r['MAE_mean']) for r in raw if r['feature_set'] in GEOM)
    groups = {f'{p}_{d}':[] for p in ('priority','rest') for d in ('cpu','gpu')}
    planned = []
    configs = {}
    for v in variants:
        candidates = [r for r in raw if r['experiment'].split('__')[0]==v]
        geom_best = min(float(r['MAE_mean']) for r in candidates if r['feature_set'] in GEOM)
        priority = 'priority' if geom_best <= 1.15*best else 'rest'
        device = 'gpu' if v in GPU else 'cpu'
        group = f'{priority}_{device}'
        # Every new feature set uses the original LF parameter overrides.
        # Preserve registry model name, e.g. Ridge with log_log=True.
        template = by_name[f'{v}__LF__raw']
        new = []
        for feature in (GEOM if v.endswith('LogLog') else FEATURES):
            name = f'{v}__{feature}__raw'
            if name in by_name:
                continue
            e = deepcopy(template)
            e.update(name=name, features=feature, cleaning='raw')
            new.append(e)
            planned.append({'group':group,'variant':v,'experiment':name,'feature_set':feature,'model':e['model'],'geom_best_mae':geom_best})
        if new:
            groups[group].append(v)
            configs[v] = {'target':'WL','wandb_project':cfg.get('wandb_project','ant-morphology-prediction'),'wandb_group':'WL-grid-extension','job_type':'benchmark','experiments':new}
    counts = {g:sum(r['group']==g for r in planned) for g in groups}
    assert counts=={'priority_cpu':80,'priority_gpu':21,'rest_cpu':70,'rest_gpu':39}, counts
    assert len(planned)==210 and len({r['experiment'] for r in planned})==210
    assert not set(by_name)&{r['experiment'] for r in planned}
    OUT.mkdir(parents=True, exist_ok=False)
    for v, c in configs.items():
        (OUT/f'{v}.yaml').write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
    for g, vs in groups.items():
        (OUT/f'{g}.txt').write_text('\n'.join(vs)+'\n',encoding='utf-8')
        print(f'{g}: {len(vs)} jobs, {counts[g]} configurations')
    with (OUT/'plan.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(planned[0]));w.writeheader();w.writerows(planned)
    print(f'Created {len(planned)} new configurations in {OUT}. No training submitted.')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if OUT.exists():
        parser.error("WL grid already present. Use python scripts/benchmark_catalogue.py --write-wl")
    main()
