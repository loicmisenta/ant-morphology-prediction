"""Tune selected benchmark models on the historical development cohort only."""
import argparse
import copy
import hashlib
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

TARGETS = ("WL", "HL", "EL", "TL")
GPU_MODELS = {"TabPFN", "MaskCNN", "ResNet18", "MLP"}


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def plan(cfg):
    # Keep historical indices and seeds unchanged for evaluate.py.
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
    # Legacy audit contract: WL's full development cohort is enforced by train.py.
    if target == "WL":
        return None
    from train import file_hash
    active = read_yaml(ROOT / "configs" / f"{target}.yaml")
    folders = sorted((reference_root / target / "full").glob("*"), reverse=True)
    pinned = read_yaml(ROOT / "configs/tuning.yaml").get("reference_campaigns", {}).get(target)
    folders.sort(key=lambda folder: folder.name != pinned)
    for folder in folders:
        manifest_path = folder / "manifest.json"
        cohort = folder / "common_development_ids.csv"
        if not manifest_path.is_file() or not cohort.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        definition = manifest.get("config")
        if definition not in (original, active):
            continue
        names = {e["name"] for e in definition["experiments"]}
        if manifest.get("smoke") or set(manifest.get("requested", [])) != names:
            continue
        if not all((folder / name / "complete.json").is_file() for name in names):
            continue
        for filename in ("features", "splits"):
            if manifest.get(f"{filename}_sha256") != file_hash(data / f"{filename}.csv"):
                raise RuntimeError(f"Reference {filename} hash differs: {folder}")
        return cohort
    raise FileNotFoundError(f"No complete reference benchmark for {target} in {reference_root}")


def selected_reference(target, original, data, reference_root, cfg):
    """For explicit selections, require the archived IDs, including WL."""
    from train import file_hash
    campaign = cfg.get("reference_campaigns", {}).get(target)
    if campaign is None:
        raise ValueError(f"Set reference_campaigns.{target} in the tuning config")
    if Path(campaign).name != campaign or campaign in (".", ".."):
        raise ValueError(f"Invalid reference campaign: {campaign}")
    folder = reference_root / target / "full" / campaign
    if not (folder / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Missing reference benchmark: {folder / 'manifest.json'}. "
            "Explicit searches (including --dry-run) require a complete benchmark. "
            "Set --reference-root to its archive or use --list to inspect the catalogue."
        )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    active = read_yaml(ROOT / "configs" / f"{target}.yaml")
    definition = manifest.get("config")
    names = {e["name"] for e in definition["experiments"]} if definition in (original, active) else set()
    if (manifest.get("target") != target or manifest.get("smoke")
            or set(manifest.get("requested", [])) != names
            or definition not in (original, active)
            or not all((folder / name / "complete.json").is_file() for name in names)):
        raise RuntimeError(f"Reference benchmark is not complete or differs: {folder}")
    for filename in ("features", "splits"):
        if manifest.get(f"{filename}_sha256") != file_hash(data / f"{filename}.csv"):
            raise RuntimeError(f"Reference {filename} hash differs: {folder}")
    cohort = folder / "common_development_ids.csv"
    if not cohort.is_file():
        raise FileNotFoundError(cohort)
    return cohort


def historical_config(target):
    """Immutable eligibility policy, from the original tuning revision.

    The active target YAML is the sole experiment catalogue; the Git revision
    is consulted only to preserve the historical cohort and audit old manifests.
    """
    raw = subprocess.check_output(["git", "show",
        f"93100b29100dfaca9f06b464e1f6939d08fec731:configs/{target}.yaml"], cwd=ROOT)
    return yaml.safe_load(raw.decode("utf-8"))


def catalogue(target):
    original = historical_config(target)
    active = read_yaml(ROOT / "configs" / f"{target}.yaml")
    experiments = active["experiments"]
    names = [exp["name"] for exp in experiments]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate experiment names for {target}")
    if experiments[:len(original["experiments"])] != original["experiments"]:
        raise ValueError(f"Historical experiment prefix changed for {target}")
    return original, experiments


def select_experiments(experiments, selectors=None, features=None, cleaning=None):
    filtered = [e for e in experiments
                if (not features or e["features"] in features)
                and (not cleaning or e.get("cleaning", "raw") == cleaning)]
    if not selectors:
        return filtered
    selected = set()
    for selector in selectors:
        # Exact experiment name takes precedence; otherwise select a model family.
        exact = [e for e in filtered if e["name"] == selector]
        matches = exact or [e for e in filtered if e["model"] == selector]
        if not matches:
            raise ValueError(f"No experiment matches {selector!r} with these filters; use --list --target")
        selected.update(e["name"] for e in matches)
    return [e for e in filtered if e["name"] in selected]


def tuning_seed(cfg, target, name):
    tasks = plan(cfg)
    if (target, name) in tasks:
        return cfg["seed"] + tasks.index((target, name))
    # Stable across invocations, selection order and Python processes.
    digest = hashlib.sha256(f"{target}/{name}".encode("utf-8")).digest()
    return cfg["seed"] + len(tasks) + int.from_bytes(digest[:4], "big")


def tuning_space(cfg, model):
    from src.training.registry import get_param_grid
    if model in cfg["spaces"]:
        return cfg["spaces"][model]
    # Use the registry's existing grids for models absent from tuning.yaml.
    grid = get_param_grid(model)
    if not grid or len(ParameterGrid(grid)) <= 1:
        raise ValueError(f"{model} has no useful tuning grid; add one to configs/tuning.yaml")
    return {"grid": grid, "trials": cfg.get("default_trials", 12)}


def prepare_trials(cfg, target, base, args):
    from src.training.registry import get_default_params
    model = base["model"]
    if args.index is not None:
        # Exact historical grid and seed (preserves old index behaviour).
        space = cfg["spaces"][model]
        seed = cfg["seed"] + args.index
    else:
        space = tuning_space(cfg, model)
        seed = tuning_seed(cfg, target, base["name"])
    if space["trials"] < 1:
        raise ValueError(f"Invalid trial budget for {model}")
    trials = trial_params(get_default_params(model), base.get("params", {}), space, seed)
    if args.smoke:
        trials = trials[:1]
    if args.limit is not None:
        trials = trials[:args.limit]
    return trials, seed, space


def run_experiment(target, original, base, trials, seed, space, cohort, args):
    name = base["name"]
    model = base["model"]
    legacy = args.index is not None
    campaign = copy.deepcopy(original)
    # Same output tree. The explicit marker prevents historical freeze_selection.py
    # from mistaking extra trials for the immutable 207-trial historical plan.
    campaign["job_type"] = "tuning" if legacy else "tuning_selected"
    campaign["wandb_group"] = f"{target}-tuning-{name}"
    if not legacy:
        campaign["tuning_selection"] = {"base_experiment": name, "search_seed": seed,
            "space": space, "reference_campaign": cohort.parent.name}
    chosen = []
    for i, params in enumerate(trials):
        exp = copy.deepcopy(base)
        exp.update(name=f"{name}__tune_{i:03d}", params=params, base_experiment=name, trial=i)
        campaign["experiments"].append(exp)
        chosen.append(exp["name"])
    device = args.device or ("cuda" if model in GPU_MODELS else "cpu")
    # train.py intersects all original and selected-trial eligibility, then checks
    # the exact archived IDs and folds BEFORE fitting any model.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tuning.yaml")
    parser.add_argument("--list", action="store_true", help="List the historical plan or all experiments for --target")
    parser.add_argument("--index", type=int, help="Index in the original tuning plan (legacy)")
    parser.add_argument("--target", type=str.upper, choices=TARGETS)
    parser.add_argument("--model", "--experiment", nargs="+", dest="models",
                        help="One or more exact experiment names or model families")
    parser.add_argument("--features", nargs="+", help="Filter feature sets, e.g. LF HOG_LF")
    parser.add_argument("--cleaning", choices=["raw", "clean"])
    parser.add_argument("--dry-run", action="store_true", help="Print trial counts and validate reference manifests, without training")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, help="Limit trials per experiment, including the baseline")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Override automatic CPU/GPU selection")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol")
    parser.add_argument("--reference-root", type=Path, default=ROOT / "results/cluster")
    parser.add_argument("--output", type=Path, default=ROOT / "results/tuning")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"])
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    tasks = plan(cfg)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.index is not None and (args.target or args.models or args.features or args.cleaning or args.list):
        parser.error("--index cannot be combined with explicit selection or --list")
    if not args.target and (args.models or args.features or args.cleaning):
        parser.error("--target is required with model or feature filters")
    if args.list and not args.target:
        for index, (target, name) in enumerate(tasks):
            print(f"{index:02d}  {target}  {name}")
        return
    if args.target:
        target = args.target
        original, experiments = catalogue(target)
        try:
            bases = select_experiments(experiments, args.models, args.features, args.cleaning)
        except ValueError as exc:
            parser.error(str(exc))
        if not bases:
            parser.error("No matching experiment")
        if args.list:
            for e in bases:
                print(f"{target:2}  {e['name']:45}  {e['model']:25}  {e['features']}")
            return
        if not args.models:
            parser.error("Specify --model (or use --list to see available experiments)")
        cohort = selected_reference(target, original, args.data.resolve(), args.reference_root.resolve(), cfg)
    else:
        if args.index is None or not 0 <= args.index < len(tasks):
            parser.error(f"Use --target and --model, or legacy --index between 0 and {len(tasks) - 1}")
        target, name = tasks[args.index]
        original, _ = catalogue(target)
        bases = [next(e for e in original["experiments"] if e["name"] == name)]
        cohort = reference_cohort(target, original, args.data.resolve(), args.reference_root.resolve())
    # Resolve every requested search before starting the first training run.
    prepared = [(base, *prepare_trials(cfg, target, base, args)) for base in bases]
    for base, trials, seed, _ in prepared:
        device = args.device or ("cuda" if base["model"] in GPU_MODELS else "cpu")
        print(f"PLAN {target} / {base['name']}: {len(trials)} trials, device={device}, search_seed={seed}")
    print(f"Total: {sum(len(trials) for _, trials, _, _ in prepared)} trials; reference={cohort}", flush=True)
    if args.dry_run:
        return
    for base, trials, seed, space in prepared:
        run_experiment(target, original, base, trials, seed, space, cohort, args)


if __name__ == "__main__":
    main()
