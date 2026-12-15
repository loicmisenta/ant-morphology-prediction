"""Run development-only morphological benchmarks on a common cohort."""

import argparse
import gc
import hashlib
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml

from src.features.feature_sets import get_feature_set, get_target_feature_set
from src.preprocessing.dataset import select_target_data, load_model_inputs
from src.training.registry import get_default_params, get_modality
from src.training.splits import load_splits, attach_splits
from src.training.benchmark import cross_validate, summarize_cv, get_common_ids

ID = "specimen_id"
SEED = 42


def source_revision():
    """Record provenance when available, without inheriting a parent repo's HEAD."""
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cluster")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-n", type=int, default=16)
    parser.add_argument("--only", nargs="+", help="Run named experiments; keep the common cohort defined by the full config.")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=os.getenv("WANDB_MODE", "online"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--expected-cohort", type=Path, help="Require exact reference specimen IDs and folds before training.")
    return parser.parse_args()


def relocate_visual_paths(df, data):
    """Rebase saved Windows paths without touching the original CSV."""
    df = df.copy()
    for col in df.columns:
        if col.endswith("_mask_file"):
            directory = "masks"
        elif col.endswith("_photo_file"):
            directory = "photos"
        else:
            continue

        def relocate(value):
            if pd.isna(value) or not str(value).strip():
                return None
            parts = str(value).replace("\\", "/").split("/")
            if len(parts) < 3 or parts[-3] != directory or not parts[-1].endswith(".npy"):
                raise ValueError(f"Unexpected visual path in {col}: {value}")
            path = data / directory / parts[-2] / parts[-1]
            if not path.is_file():
                raise FileNotFoundError(f"Transferred visual input missing: {path}")
            return str(path)

        df[col] = df[col].map(relocate)
    return df


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def effective_params(cfg, device, smoke):
    defaults = get_default_params(cfg["model"])
    overrides = dict(cfg.get("params", {}))
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown parameters for {cfg['model']}: {unknown}")
    params = {**defaults, **overrides}
    if "device" in params:
        params["device"] = device
    if "n_jobs" in params and os.getenv("SLURM_CPUS_PER_TASK"):
        params["n_jobs"] = min(int(params["n_jobs"]), int(os.environ["SLURM_CPUS_PER_TASK"])) if params["n_jobs"] and params["n_jobs"] > 0 else int(os.environ["SLURM_CPUS_PER_TASK"])
    if smoke:
        for key, value in {"max_epochs": 2, "head_epochs": 1, "patience": 1}.items():
            if key in params and cfg["model"] in ("MLP", "MaskCNN", "ResNet18"):
                params[key] = value
        if "n_estimators" in params:
            params["n_estimators"] = 2 if cfg["model"] == "TabPFN" else min(10, params["n_estimators"])
    return params


def feature_columns(target, feature_set):
    # The eye is not segmented; the head is an explicit proxy for EL.
    if target == "EL":
        return get_feature_set(feature_set, prefix="head")
    return get_target_feature_set(target, feature_set)


def main():
    args = arguments()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target = cfg["target"].upper()
    if target not in ("WL", "HL", "EL", "TL"):
        raise ValueError(f"Unsupported target: {target}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Run inside a GPU allocation.")
    if args.smoke and args.smoke_n < 4:
        raise ValueError("Use at least four specimens per fold for a smoke test.")
    device = args.device
    data = args.data.resolve()
    splits = load_splits(data / "splits.csv", id_column=ID)
    df = pd.read_csv(data / "features.csv", dtype={ID: str}, low_memory=False)
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError("Invalid feature IDs.")
    if set(df[ID]) != set(splits[ID]):
        raise ValueError("Feature and split IDs differ; verify dataset transfer.")
    if {"split", "fold"}.issubset(df.columns):
        saved = df.set_index(ID)[["split", "fold"]].sort_index()
        expected = splits.set_index(ID)[["split", "fold"]].sort_index()
        pd.testing.assert_frame_equal(saved, expected, check_dtype=False)
    df = attach_splits(df, splits, id_column=ID)
    dev = df.loc[df["split"].eq("development")].sort_values(ID).reset_index(drop=True)
    if set(dev["fold"]) != set(range(5)):
        raise ValueError("Expected the five historical folds 0–4.")
    if len(dev) != 2804:
        raise ValueError(f"Expected 2804 development specimens, got {len(dev)}.")
    # Do not load or score any held-out test images.
    dev = relocate_visual_paths(dev, data)
    experiments = cfg["experiments"]
    if not experiments or len({e['name'] for e in experiments}) != len(experiments):
        raise ValueError("Experiment names must be nonempty and unique.")
    available = {}
    availability = []
    for exp in experiments:
        name = exp["name"]
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid experiment name: {name}")
        cleaning = exp.get("cleaning", "raw")
        if cleaning not in ("raw", "clean") or (cleaning == "clean" and target != "WL"):
            raise ValueError("The clean protocol is defined only for WL.")
        modality = exp.get("modality", get_modality(exp["model"]))
        if modality != get_modality(exp["model"]):
            raise ValueError(f"Incompatible modality for {name}")
        visual_part = {"WL": "thorax", "HL": "head", "EL": "head", "TL": "body"}[target]
        cols = feature_columns(target, exp["features"])
        selected, cols, visual_col = select_target_data(
            dev, target=target, feature_set=exp["features"], modality=modality,
            visual_part=visual_part, columns=cols,
        )
        if selected.empty:
            raise ValueError(f"No eligible specimens for {name}.")
        available[name] = selected, cols, visual_col
        availability.append({"experiment": name, "N_available": len(selected), "N_reference": len(dev), "N_features": len(cols)})

    common_ids = set(get_common_ids(*(v[0] for v in available.values()), id_column=ID))
    common = dev.loc[dev[ID].isin(common_ids)].copy()
    if common.empty or set(common["fold"]) != set(range(5)):
        raise RuntimeError("Common cohort does not contain all five folds.")
    if target == "WL" and len(common) != len(dev):
        raise ValueError("WL must retain the full 2804-specimen development cohort.")
    if cfg.get("job_type") in ("tuning", "tuning_selected"):
        # The original catalogue fixes eligibility independently of trial selection.
        base_sets = [set(available[e["name"]][0][ID]) for e in experiments if "trial" not in e]
        if not base_sets or set.intersection(*base_sets) != common_ids:
            raise ValueError("Tuning trials changed the benchmark cohort.")
    full_common_n = len(common)
    if args.expected_cohort is not None:
        reference = pd.read_csv(args.expected_cohort, dtype={ID: str})[[ID, "fold"]]
        pd.testing.assert_frame_equal(
            common[[ID, "fold"]].sort_values(ID).reset_index(drop=True),
            reference.sort_values(ID).reset_index(drop=True), check_dtype=False,
        )
    if args.smoke:
        common = pd.concat([
            group.sample(min(args.smoke_n, len(group)), random_state=SEED + int(fold))
            for fold, group in common.groupby("fold")
        ])
    common = common.sort_values(ID).reset_index(drop=True)
    common_ids = set(common[ID])
    for name, (selected, cols, visual_col) in available.items():
        selected = selected.loc[selected[ID].isin(common_ids)].sort_values(ID).reset_index(drop=True)
        if selected[ID].tolist() != common[ID].tolist():
            raise RuntimeError(f"Cohort alignment failed: {name}")
        available[name] = selected, cols, visual_col
    requested = set(args.only or available)
    if requested - set(available):
        raise ValueError(f"Unknown experiments: {requested - set(available)}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output.resolve() / target / ("smoke" if args.smoke else "full") / f"{stamp}-{os.getenv('SLURM_JOB_ID', 'local')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    packages = {}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "torchvision", "tabpfn", "scikit-image", "wandb"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    commit = source_revision()
    manifest = {"target": target, "config": cfg, "requested": sorted(requested), "seed": SEED,
                "smoke": args.smoke, "device": device, "git_commit": commit,
                "packages": packages, "same_training_rows": False, "validation_fraction": 0.15,
                "features_sha256": file_hash(data / "features.csv"), "splits_sha256": file_hash(data / "splits.csv"),
                "source_hashes": {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / "src").rglob("*.py"))},
                "train_script_sha256": file_hash(Path(__file__).resolve()),
                "full_common_n": full_common_n, "N_common": len(common), "data": str(data)}
    save_json(run_dir / "manifest.json", manifest)
    pd.DataFrame(availability).assign(N_common_full=full_common_n, N_evaluated=len(common)).to_csv(run_dir / "availability.csv", index=False)
    common[[ID, "fold"]].to_csv(run_dir / "common_development_ids.csv", index=False)
    print(f"{target} | common cohort: {len(common)}/{len(dev)} (full: {full_common_n}) | {run_dir}", flush=True)
    print(common.groupby("fold").size(), flush=True)
    summaries = []
    for exp in experiments:
        name = exp["name"]
        if name not in requested:
            continue
        params = effective_params(exp, device, args.smoke)
        selected, cols, visual_col = available[name]
        folder = run_dir / name
        folder.mkdir()
        cleaning = exp.get("cleaning", "raw")
        run_config = {"target": target, "experiment": name, "model": exp["model"], "features": exp["features"],
                      "feature_columns": cols, "cleaning": cleaning, "params": params, "seed": SEED, "device": device,
                      "smoke": args.smoke, "n_common": len(common), "git_commit": commit, "campaign": run_dir.name,
                      "same_training_rows": False, "validation_fraction": 0.15,
                      "job_type": "smoke" if args.smoke else cfg.get("job_type", "benchmark"),
                      "base_experiment": exp.get("base_experiment", name), "trial": exp.get("trial")}
        save_json(folder / "config.json", run_config)
        print(f"\n{name}", flush=True)
        run = None
        X = y = None
        success = False
        try:
            if args.wandb_mode != "disabled":
                import wandb
                run = wandb.init(project=cfg.get("wandb_project", "ant-morphology-prediction"),
                                 group=(f"{target}-smoke-{run_dir.name}" if args.smoke else
                                        cfg.get("wandb_group", f"{target}-full-{run_dir.name}")),
                                 name=f"{target}__{name}", job_type=run_config["job_type"],
                                 config=run_config, mode=args.wandb_mode, dir=str(folder))
                run.define_metric("fold")
                run.define_metric("cv/*", step_metric="fold")
            X, y = load_model_inputs(selected, target, cols, visual_col)
            kwargs = {"wandb_run": run, "history_dir": folder}
            scores, preds = cross_validate(model_name=exp["model"], X=X, y=y, df=selected, master_splits=splits,
                                           params=params, random_state=SEED, validation_fraction=0.15,
                                           same_training_rows=False, verbose=True, cleaning=cleaning, target=target, **kwargs)
            if len(scores) != 5 or not preds[ID].is_unique or set(preds[ID].astype(str)) != common_ids:
                raise RuntimeError("Incomplete or inconsistent out-of-fold predictions.")
            for frame in (scores, preds):
                frame["experiment"] = name
                frame["feature_set"] = exp["features"]
                frame["cleaning"] = cleaning
            scores.to_csv(folder / "cv_scores.csv", index=False)
            preds.to_csv(folder / "cv_predictions.csv", index=False)
            summary = {"experiment": name, "model": exp["model"], "feature_set": exp["features"], "cleaning": cleaning, **summarize_cv(scores)}
            save_json(folder / "summary.json", summary)
            summaries.append(summary)
            pd.DataFrame(summaries).sort_values("MAE_mean").to_csv(run_dir / "comparison.csv", index=False)
            save_json(folder / "complete.json", {"experiment": name})
            success = True
        finally:
            try:
                if run is not None:
                    run.finish(exit_code=0 if success else 1)
            finally:
                del X, y
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
    print(pd.DataFrame(summaries).sort_values("MAE_mean").to_string(index=False), flush=True)
    print(f"Saved results: {run_dir}\nFinal test untouched.", flush=True)


if __name__ == "__main__":
    main()
