"""Run reproducible, development-only tuning with the existing benchmark runner."""
import argparse
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from sklearn.model_selection import ParameterGrid


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def plan(cfg):
    return [(target, name) for target, names in cfg["finalists"].items() for name in names]


def canonical(params):
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def trial_params(defaults, overrides, space, seed):
    grid = space["grid"]
    if set(grid) - set(defaults):
        raise ValueError(f"Unknown parameters: {set(grid) - set(defaults)}")
    baseline = {**defaults, **overrides}
    seen = {canonical(baseline)}
    candidates = []
    for patch in ParameterGrid(grid):
        params = {**baseline, **patch}
        key = canonical(params)
        if key not in seen:
            seen.add(key)
            candidates.append(patch)
    random.Random(seed).shuffle(candidates)
    return [dict(overrides)] + [dict(overrides, **p) for p in candidates[:space["trials"] - 1]]


def reference_cohort(target, original, data, reference_root):
    # WL was previously run locally. Its full development cohort is enforced by train.py.
    if target == "WL":
        return None
    from train import file_hash
    names = {e["name"] for e in original["experiments"]}
    for folder in sorted((reference_root / target / "full").glob("*"), reverse=True):
        manifest_path = folder / "manifest.json"
        cohort = folder / "common_development_ids.csv"
        if not manifest_path.is_file() or not cohort.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("smoke") or set(manifest.get("requested", [])) != names:
            continue
        if not all((folder / name / "complete.json").is_file() for name in names):
            continue
        if manifest.get("config") != original:
            raise RuntimeError(f"Reference config differs: {folder}")
        for filename in ("features", "splits"):
            if manifest.get(f"{filename}_sha256") != file_hash(data / f"{filename}.csv"):
                raise RuntimeError(f"Reference {filename} hash differs: {folder}")
        return cohort
    raise FileNotFoundError(f"No complete reference benchmark for {target} in {reference_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tuning.yaml")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--index", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, help="Limit trials, including the baseline.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol")
    parser.add_argument("--reference-root", type=Path, default=ROOT / "results/cluster")
    parser.add_argument("--output", type=Path, default=ROOT / "results/tuning")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"])
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    tasks = plan(cfg)
    if args.list:
        for index, (target, name) in enumerate(tasks):
            print(f"{index:02d}  {target}  {name}")
        return
    if args.index is None or not 0 <= args.index < len(tasks):
        parser.error(f"Use --index between 0 and {len(tasks) - 1}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    target, name = tasks[args.index]
    original = read_yaml(ROOT / "configs" / f"{target}.yaml")
    base = next(e for e in original["experiments"] if e["name"] == name)
    model = base["model"]
    from src.training.registry import get_default_params
    trials = trial_params(get_default_params(model), base.get("params", {}), cfg["spaces"][model], cfg["seed"] + args.index)
    if args.smoke:
        trials = trials[:1]
    if args.limit is not None:
        trials = trials[:args.limit]
    # Retain ALL original experiments to preserve the common eligibility cohort.
    campaign = copy.deepcopy(original)
    campaign["job_type"] = "tuning"
    campaign["wandb_group"] = f"{target}-tuning-{name}"
    chosen = []
    for i, params in enumerate(trials):
        exp = copy.deepcopy(base)
        exp.update(name=f"{name}__tune_{i:03d}", params=params, base_experiment=name, trial=i)
        campaign["experiments"].append(exp)
        chosen.append(exp["name"])
    cohort = reference_cohort(target, original, args.data.resolve(), args.reference_root.resolve())
    # CPU-only regressors do not need CUDA computation; the existing Izar GPU
    # allocation is reused by the submission script for simplicity.
    device = "cuda" if model in {"TabPFN", "MaskCNN", "ResNet18", "MLP"} else "cpu"
    with tempfile.TemporaryDirectory(prefix="ant-tuning-") as tmp:
        path = Path(tmp) / "campaign.yaml"
        path.write_text(yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")
        cmd = [sys.executable, "-u", str(ROOT / "scripts/train.py"), "--config", str(path),
               "--data", str(args.data.resolve()), "--output", str(args.output.resolve()),
               "--device", device, "--only", *chosen]
        if cohort is not None:
            cmd += ["--expected-cohort", str(cohort)]
        if args.smoke:
            cmd += ["--smoke"]
        if args.wandb_mode:
            cmd += ["--wandb-mode", args.wandb_mode]
        print(f"TUNING {target} / {name}: {len(chosen)} trials (including baseline), device={device}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
