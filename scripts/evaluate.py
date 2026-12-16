"""Audit development-only tuning and evaluate a frozen selection."""
import argparse
import gc
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import yaml
from train import (ID, file_hash, relocate_visual_paths, feature_columns,
                   save_json, effective_params)
from tune import (plan, trial_params, canonical, reference_cohort, selected_reference,
                  catalogue, tuning_seed, tuning_space)
from src.preprocessing.dataset import select_target_data, load_model_inputs
from src.training.registry import get_default_params, get_modality
from src.training.splits import load_splits, attach_splits, get_final_split
from src.training.benchmark import (evaluate_test, compute_metrics,
    apply_training_protocol, subset_inputs, requires_inner_validation)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_ids(path):
    return pd.read_csv(path, dtype={ID: str})


def same_cohort(a, b):
    pd.testing.assert_frame_equal(
        a[[ID, "fold"]].sort_values(ID).reset_index(drop=True),
        b[[ID, "fold"]].sort_values(ID).reset_index(drop=True),
        check_dtype=False,
    )


def load_data(data):
    splits = load_splits(data / "splits.csv", id_column=ID)
    df = pd.read_csv(data / "features.csv", dtype={ID: str}, low_memory=False)
    require(df[ID].is_unique and not df[ID].isna().any(), "Invalid feature IDs")
    require(set(df[ID]) == set(splits[ID]), "Feature and split IDs differ")
    require(splits.split.eq("development").sum() == 2804 and splits.split.eq("test").sum() == 702,
            "Historical split sizes differ")
    df = attach_splits(df, splits, id_column=ID)
    return df, splits


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


@lru_cache(maxsize=None)
def revision_hashes(commit):
    """Compare each campaign with its own committed training implementation."""
    require(isinstance(commit, str) and len(commit) == 40 and all(c in "0123456789abcdef" for c in commit),
            f"Invalid training commit: {commit}")
    require(git("rev-parse", f"{commit}^{{commit}}").decode().strip() == commit,
            f"Unknown commit {commit}")
    paths = git("ls-tree", "-r", "--name-only", commit, "src").decode().splitlines()
    def digest(path):
        return hashlib.sha256(git("show", f"{commit}:{path}")).hexdigest()
    return {p: digest(p) for p in paths if p.endswith(".py")}, digest("scripts/train.py")


def current_hashes():
    return ({str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / "src").rglob("*.py"))},
            file_hash(ROOT / "scripts/train.py"))


def discover_campaigns(tuning_root, targets, include_selected=True):
    """Pin full campaigns; smoke tests are never candidates."""
    allowed = {"tuning", "tuning_selected"} if include_selected else {"tuning"}
    result = {}
    for target in targets:
        rows = []
        for path in sorted((tuning_root / target / "full").glob("*/manifest.json")):
            m = read_json(path)
            if m.get("config", {}).get("job_type") in allowed:
                require(m.get("target") == target and not m.get("smoke"), f"Invalid campaign {path}")
                rows.append({"campaign": path.parent.name, "manifest_sha256": file_hash(path)})
        require(rows, f"Missing tuning campaigns for {target}")
        result[target] = rows
    return result


def expected_trials(base, patches):
    return [{**base, "name": f"{base['name']}__tune_{i:03d}", "params": patch,
             "base_experiment": base["name"], "trial": i} for i, patch in enumerate(patches)]


def audit(cfg, df, splits, data, tuning_root, reference_root, *, verify_winners=True):
    """Validate the complete declared trial plans, OOF predictions and metrics.

    Legacy frozen configs still use the original fixed plan. New frozen configs
    pin each campaign and support both indexed and explicitly selected models.
    No test predictions or metrics are opened here.
    """
    tuning = read_yaml(ROOT / "configs/tuning.yaml")
    require(tuning["seed"] == cfg["seed"], "Tuning seed differs")
    legacy_plan = plan(tuning)
    dynamic = "tuning_campaigns" in cfg
    pinned = cfg["tuning_campaigns"] if dynamic else discover_campaigns(tuning_root, cfg["targets"], False)
    require(set(pinned) == set(cfg["targets"]), "Campaign targets differ")
    hashes = {f"{f}_sha256": file_hash(data / f"{f}.csv") for f in ("features", "splits")}
    dev = df[df.split.eq("development")].set_index(ID)
    rows, records, cohorts = [], {}, {}
    seen_legacy = set()
    for target, choice in cfg["targets"].items():
        original, all_experiments = catalogue(target)
        bases = {e["name"]: e for e in all_experiments}
        if dynamic:
            ref = selected_reference(target, original, data, reference_root, tuning)
        else:
            ref = reference_cohort(target, original, data, reference_root)
        reference_df = read_ids(ref) if ref is not None else dev.reset_index()[[ID, "fold"]]
        require(reference_df[ID].is_unique, f"Duplicate reference IDs {target}")
        same_cohort(reference_df, dev.loc[reference_df[ID]].reset_index()[[ID, "fold"]])
        cohorts[target] = reference_df
        target_count = 0
        campaign_names = set()
        for pin in pinned[target]:
            name = pin["campaign"]
            require(Path(name).name == name and name not in (".", "..") and name not in campaign_names,
                    f"Invalid or duplicate campaign {name}")
            campaign_names.add(name)
            campaign = tuning_root / target / "full" / name
            manifest_path = campaign / "manifest.json"
            require(file_hash(manifest_path) == pin["manifest_sha256"], f"Manifest changed {campaign}")
            m = read_json(manifest_path)
            kind = m["config"]["job_type"]
            require(kind in ({"tuning", "tuning_selected"} if dynamic else {"tuning"}), f"Unexpected job type {campaign}")
            require(m["target"] == target and not m["smoke"], f"Invalid campaign {campaign}")
            commit = m["git_commit"]
            if not dynamic:
                require(commit == cfg["tuning_commit"], f"Unexpected tuning commit {campaign}")
            require(m["seed"] == cfg["seed"] and m["validation_fraction"] == cfg["validation_fraction"]
                    and not m["same_training_rows"], f"Protocol differs {campaign}")
            require(all(m[k] == v for k, v in hashes.items()), f"Dataset hash differs {campaign}")
            source, train_hash = revision_hashes(commit)
            require(m["source_hashes"] == source and m["train_script_sha256"] == train_hash,
                    f"Training source differs from committed revision: {campaign}")
            for pkg, v in m["packages"].items():
                if v is not None:
                    require(version(pkg) == v, f"Package version changed: {pkg}")
            common = read_ids(campaign / "common_development_ids.csv")
            require(common[ID].is_unique and len(common) == choice["n_development"] == m["N_common"], f"Invalid cohort {campaign}")
            same_cohort(common, reference_df)
            require(set(common[ID]) <= set(dev.index), "Test specimen found in CV")
            experiments = m["config"]["experiments"]
            n_original = len(original["experiments"])
            require(experiments[:n_original] == original["experiments"], f"Original benchmark differs {campaign}")
            declared = experiments[n_original:]
            require(bool(declared), f"Missing trial definitions {campaign}")
            base_name = declared[0]["base_experiment"]
            require(base_name in bases, f"Unknown base experiment {base_name}")
            base = bases[base_name]
            if kind == "tuning":
                require((target, base_name) in legacy_plan, f"Unknown legacy finalist {base_name}")
                require((target, base_name) not in seen_legacy, f"Duplicate legacy finalist {base_name}")
                seen_legacy.add((target, base_name))
                seed = tuning["seed"] + legacy_plan.index((target, base_name))
                space = tuning["spaces"][base["model"]]
            else:
                meta = m["config"]["tuning_selection"]
                seed = tuning_seed(tuning, target, base_name)
                space = tuning_space(tuning, base["model"])
                require(meta["base_experiment"] == base_name and meta["search_seed"] == seed
                        and meta["space"] == space and meta["reference_campaign"] == ref.parent.name,
                        f"Selected tuning plan differs {campaign}")
            patches = trial_params(get_default_params(base["model"]), base.get("params", {}), space, seed)
            expected = expected_trials(base, patches)
            require(declared == expected and set(m["requested"]) == {e["name"] for e in expected}
                    and len(m["requested"]) == len(expected),
                    f"Incomplete/changed tuning grid {campaign}; full trials required")
            device = m["device"]
            require(device in ("cpu", "cuda"), f"Invalid device {campaign}")
            if kind == "tuning":
                require(device == ("cuda" if base["model"] in {"TabPFN", "MaskCNN", "ResNet18", "MLP"} else "cpu"),
                        f"Legacy device differs {campaign}")
            for exp in expected:
                name = exp["name"]
                key = (target, name)
                require(key not in records, f"Duplicate trial {key}; resolve repeated campaigns before selection")
                folder = campaign / name
                require((folder / "complete.json").is_file(), f"Incomplete: {folder}")
                c = read_json(folder / "config.json")
                require(c["target"] == target and c["experiment"] == name and c["campaign"] == campaign.name
                        and c["job_type"] == kind and not c["smoke"] and c["trial"] == exp["trial"]
                        and c["base_experiment"] == base_name and c["model"] == base["model"]
                        and c["features"] == base["features"] and c["cleaning"] == base.get("cleaning", "raw")
                        and c["device"] == device and c["git_commit"] == commit
                        and c["seed"] == cfg["seed"] and c["validation_fraction"] == cfg["validation_fraction"]
                        and not c["same_training_rows"] and c["n_common"] == len(common), f"Trial config differs {folder}")
                # Existing Izar jobs use four CPUs. The runtime clamp must not depend on
                # the resources of the node doing the audit.
                previous = os.environ.pop("SLURM_CPUS_PER_TASK", None)
                try:
                    params = effective_params(exp, device, False)
                    if "n_jobs" in params and params["n_jobs"] != c["params"].get("n_jobs"):
                        os.environ["SLURM_CPUS_PER_TASK"] = "4"
                        params = effective_params(exp, device, False)
                finally:
                    os.environ.pop("SLURM_CPUS_PER_TASK", None)
                    if previous is not None:
                        os.environ["SLURM_CPUS_PER_TASK"] = previous
                require(canonical(c["params"]) == canonical(params), f"Hyperparameters differ {folder}")
                require(c["feature_columns"] == feature_columns(target, c["features"]), f"Features differ {folder}")
                p = read_ids(folder / "cv_predictions.csv")
                s = pd.read_csv(folder / "cv_scores.csv").set_index("fold").sort_index()
                require(p[ID].is_unique and len(p) == len(common), f"Invalid OOF count {folder}")
                same_cohort(p, common)
                require(set(s.index) == set(range(5)) and len(s) == 5, f"Invalid folds {folder}")
                require(np.isfinite(p[["y_true", "y_pred"]]).all().all(), f"Nonfinite predictions {folder}")
                np.testing.assert_allclose(p.y_true, dev.loc[p[ID], target].to_numpy(dtype=np.float32), rtol=1e-6, atol=1e-7)
                for fold, group in p.groupby("fold"):
                    metrics = compute_metrics(group.y_true, group.y_pred)
                    for metric, value in metrics.items():
                        np.testing.assert_allclose(s.loc[fold, metric], value, rtol=2e-5, atol=2e-6, equal_nan=True)
                    if c["model"] in ("MaskCNN", "ResNet18", "MLP"):
                        h = pd.read_csv(folder / "history" / f"fold_{int(fold)+1}.csv")
                        require(len(h) == s.loc[fold, "epochs_ran"] and 1 <= len(h) <= c["params"]["max_epochs"], f"Epoch count differs {folder}")
                        require(h.epoch.tolist() == list(range(1, len(h)+1)), f"Invalid epoch sequence {folder}")
                        require(np.isfinite(h[["train_loss", "train_mae", "val_loss", "val_mae", "val_rmse"]]).all().all(), f"Nonfinite learning history {folder}")
                        best = int(s.loc[fold, "best_epoch"])
                        require(1 <= best <= len(h), f"Invalid best epoch {folder}")
                        np.testing.assert_allclose(h.loc[h.epoch.eq(best), "val_mae"].iloc[0], h.val_mae.min(), rtol=1e-6, atol=1e-7)
                mae = float(s.MAE.mean())
                require(np.isfinite(mae), f"Invalid MAE {folder}")
                np.testing.assert_allclose(read_json(folder / "summary.json")["MAE_mean"], mae, rtol=1e-8, atol=1e-9)
                records[key] = {"config": c, "folder": str(folder), "mae": mae}
                rows.append({"target": target, "experiment": name, "campaign": campaign.name,
                             "model": c["model"], "features": c["features"], "MAE_mean": mae,
                             "MAE_std": float(s.MAE.std(ddof=1)), "N": len(p), "git_commit": commit})
                target_count += 1
        if verify_winners:
            require(target_count == choice["expected_trials"], f"Expected {choice['expected_trials']} trials for {target}, got {target_count}")
        print(f"{target}: {target_count} trials audited", flush=True)
    require(seen_legacy == set(legacy_plan), "Missing legacy tuning finalists")
    if verify_winners:
        require(len(records) == cfg["expected_trials"], "Trial count differs")
    ranking = pd.DataFrame(rows).sort_values(["target", "MAE_mean", "experiment"])
    winners = {}
    for target, choice in cfg["targets"].items():
        top = ranking[ranking.target.eq(target)].iloc[0]
        rec = records[(target, top.experiment)]
        c = rec["config"]
        if verify_winners:
            require(top.experiment == choice["experiment"] and top.campaign == choice["campaign"], f"Frozen winner differs for {target}")
            np.testing.assert_allclose(top.MAE_mean, choice["cv_mae"], rtol=1e-7, atol=1e-8)
            require(all(c[k] == choice[k] for k in ("model", "features", "cleaning")), f"Frozen model differs {target}")
            require(all(c["params"][k] == v for k, v in choice["selected_params"].items()), f"Frozen parameters differ {target}")
            if dynamic:
                require(c["git_commit"] == choice["git_commit"] and canonical(c["params"]) == canonical(choice["selected_params"]), f"Frozen revision or parameters differ {target}")
        winners[target] = rec
    print(f"ALL {len(records)} TUNING TRIALS VALIDATED", flush=True)
    return ranking, winners, cohorts, hashes


def eligible(df, target, exp):
    return select_target_data(df, target=target, feature_set=exp["features"],
        modality=get_modality(exp["model"]), visual_part={"WL":"thorax", "HL":"head", "EL":"head", "TL":"body"}[target],
        columns=feature_columns(target, exp["features"]))


def save_model(model, name, folder):
    if name == "TabPFN":
        from tabpfn.model_loading import save_fitted_tabpfn_model
        path = folder / "model.tabpfn_fit"
        save_fitted_tabpfn_model(model, path)
    else:
        import joblib
        if name in ("MaskCNN", "ResNet18", "MLP"):
            model.model_.to("cpu")
            model.device_ = torch.device("cpu")
            model.device = "cpu"
        path = folder / "model.joblib"
        joblib.dump(model, path)
    return path.name


def evaluate_target(target, rec, cohort, cfg, df, splits, data, folder, wandb_mode):
    c = rec["config"]
    original, _ = catalogue(target)
    dev = df[df.split.eq("development") & df[ID].isin(cohort[ID])].copy()
    test = df[df.split.eq("test")].copy()
    # Keep the original benchmark's test cohort; never silently shrink it for a new winner.
    test_ids = set(test[ID])
    for exp in original["experiments"]:
        selected, _, _ = eligible(test, target, exp)
        test_ids &= set(selected[ID])
    test = test[test[ID].isin(test_ids)]
    require(len(test) > 0, f"Empty eligible test cohort {target}")
    selected, cols, visual = eligible(pd.concat([dev, test], ignore_index=True), target, c)
    selected = selected.sort_values(ID).reset_index(drop=True)
    require(set(selected[ID]) == set(cohort[ID]) | test_ids, "Final sample selection differs")
    require(cols == c["feature_columns"], "Feature order changed")
    split = apply_training_protocol(selected, get_final_split(selected, splits,
                validation_fraction=cfg["validation_fraction"], random_state=cfg["seed"]),
                cleaning=c["cleaning"], target=target, validation_fraction=cfg["validation_fraction"], random_state=cfg["seed"])
    uses_inner = requires_inner_validation(c["model"])
    fit_idx = split["inner_train_idx"] if uses_inner else split["train_idx"]
    inner_idx = split["inner_val_idx"] if uses_inner else np.array([], dtype=int)
    test_idx = split["test_idx"]
    require(not (set(fit_idx) & set(test_idx) or set(inner_idx) & set(test_idx)), "Test leakage")
    folder.mkdir(parents=True, exist_ok=False)
    for name, indices in [("fit", fit_idx), ("inner_validation", inner_idx), ("test", test_idx)]:
        selected.iloc[indices][[ID]].to_csv(folder / f"{name}_ids.csv", index=False)
    final_config = {**c, "job_type":"final_evaluation", "source_campaign":c["campaign"],
                    "cv_mae": rec["mae"], "test_cohort_policy":cfg["test_cohort_policy"],
                    "n_development":len(dev), "n_fit":len(fit_idx), "n_inner_validation":len(inner_idx),
                    "n_test":len(test), "n_test_total":702,
                    "reused_test": "tuning_campaigns" in cfg}
    save_json(folder / "config.json", final_config)
    print(f"{target}: fit={len(fit_idx)}, inner_validation={len(inner_idx)}, test={len(test)}/702", flush=True)
    run = None
    success = False
    try:
        if wandb_mode != "disabled":
            import wandb
            run = wandb.init(project=cfg["wandb_project"], group="final-evaluation",
                job_type="final_evaluation", name=f"{target}__{c['model']}__final", config=final_config,
                mode=wandb_mode, dir=str(folder))
        X, y = load_model_inputs(selected, target, cols, visual)
        model, metrics, preds = evaluate_test(c["model"], X, y, selected, splits,
            params=c["params"], validation_fraction=cfg["validation_fraction"], random_state=cfg["seed"],
            same_training_rows=False, cleaning=c["cleaning"], target=target)
        require(preds[ID].is_unique and set(preds[ID]) == test_ids, "Invalid final predictions")
        preds.to_csv(folder / "test_predictions.csv", index=False)
        history = getattr(model, "history_", None)
        if history:
            pd.DataFrame(history).to_csv(folder / "learning_history.csv", index=False)
            if run is not None:
                run.define_metric("epoch")
                run.define_metric("learning/*", step_metric="epoch")
                for row in history:
                    run.log({"epoch":row["epoch"], **{f"learning/{k}":v for k,v in row.items() if k != "epoch" and isinstance(v,(int,float,np.number))}})
            metrics["best_epoch"] = int(model.best_epoch_)
            metrics["epochs_ran"] = len(history)
        result = {"target":target, "experiment":c["experiment"], "features":c["features"],
                  "cleaning":c["cleaning"], "cv_MAE_mean":rec["mae"], "test_coverage":len(test)/702,
                  "n_fit":len(fit_idx), "n_inner_validation":len(inner_idx), **metrics}
        save_json(folder / "test_metrics.json", result)
        if run is not None:
            for k,v in metrics.items():
                if isinstance(v,(int,float,np.number)):
                    run.summary[f"test/{k}"] = v
            run.summary["test/coverage"] = len(test)/702
        try:
            model_file = save_model(model, c["model"], folder)
            save_json(folder / "model_status.json", {"saved":True, "file":model_file, "reload_verified":False})
        except Exception as error:
            save_json(folder / "model_status.json", {"saved":False, "error":str(error)})
            print(f"WARNING: {target} model serialization failed: {error}", flush=True)
        save_json(folder / "complete.json", {"target":target, "evaluation_complete":True})
        success = True
        return result
    finally:
        if run is not None:
            run.finish(exit_code=0 if success else 1)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--config", type=Path, default=ROOT/"configs/final.yaml")
    p.add_argument("--data", type=Path, default=ROOT/"data/processed/unified_protocol")
    p.add_argument("--artifacts", type=Path, help="Directory containing cluster/ and tuning_combined/")
    p.add_argument("--tuning-root", type=Path)
    p.add_argument("--reference-root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--wandb-mode", choices=["online","offline","disabled"], default=os.getenv("WANDB_MODE","online"))
    p.add_argument("--allow-reused-test", action="store_true", help="Acknowledge a secondary evaluation on the previously used test set")
    p.add_argument("--target", nargs="+", choices=["WL", "HL", "EL", "TL"], help="Evaluate only these targets; the audit still checks every trial")
    args = p.parse_args()
    if args.artifacts and (args.tuning_root or args.reference_root):
        p.error("Use --artifacts or individual campaign roots.")
    if args.artifacts:
        args.tuning_root = args.artifacts / "tuning_combined"
        args.reference_root = args.artifacts / "cluster"
        if not args.tuning_root.is_dir() or not args.reference_root.is_dir():
            p.error("Install the historical archive with scripts/download_data.py --artifacts first.")
    else:
        args.tuning_root = args.tuning_root or ROOT / "results/tuning"
        args.reference_root = args.reference_root or ROOT / "results/cluster"
    args.output = args.output or ROOT / ("results/audit_check" if args.artifacts else "results/final")
    cfg = read_yaml(args.config)
    require(cfg["selection_metric"] == "MAE_mean" and cfg["test_cohort_policy"] == "intersection_of_original_benchmark_eligibility", "Unknown selection or test policy")
    require(set(cfg["targets"]) == {"WL","HL","EL","TL"}, "Expected four targets")
    data = args.data.resolve()
    df, splits = load_data(data)
    ranking, winners, cohorts, hashes = audit(cfg, df, splits, data, args.tuning_root, args.reference_root)
    output = args.output.resolve()
    if args.run and "tuning_campaigns" in cfg:
        require(output != (ROOT/"results/final").resolve(), "Evaluate revised models in a staging output, not the published results")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {"config":cfg, **hashes, "winners":winners}
    if args.audit:
        ranking.to_csv(output / "tuning_audit.csv", index=False)
        save_json(output / "audit.json", snapshot)
        print(ranking.groupby("target", sort=False).head(1).to_string(index=False))
        print("AUDIT COMPLETE — no test evaluation performed.")
        return
    if "tuning_campaigns" in cfg:
        require(args.allow_reused_test, "Historical test set already used; explicit --allow-reused-test is required")
    # Never evaluate on silently changed model code. Historical winners can be
    # reproduced from their original revision or kept as archived results.
    requested = set(args.target or winners)
    selected_winners = {target: rec for target, rec in winners.items() if target in requested}
    current = current_hashes()
    for target, rec in selected_winners.items():
        archived = revision_hashes(rec["config"]["git_commit"])
        require(current == archived, f"Training source differs for {target}; retain the audited archived result or reproduce the exact revision")
    require((output / "audit.json").exists(), "Run --audit and review it before --run")
    require(read_json(output / "audit.json") == snapshot, "Audit snapshot differs; stop and review")
    require(torch.cuda.is_available(), "Run final evaluation on a GPU node")
    require(not any((output / t).exists() for t in cfg["targets"]), "Final results already exist. Do not repeat test evaluation automatically.")
    with (output / "evaluation.lock").open("x", encoding="utf-8") as lock:
        lock.write(str(os.getenv("SLURM_JOB_ID", "local")))
    df = relocate_visual_paths(df, data)
    results = []
    for target, rec in selected_winners.items():
        results.append(evaluate_target(target, rec, cohorts[target], cfg, df, splits, data, output / target, args.wandb_mode))
        pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)
    print("FINAL EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
