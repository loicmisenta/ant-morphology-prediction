"""Audit the frozen tuning campaign, then evaluate the four selected models once."""
import argparse
import gc
import json
import os
from pathlib import Path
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
from tune import plan, trial_params, canonical, reference_cohort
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


def audit(cfg, df, splits, data, tuning_root, reference_root):
    """Read only development predictions; never fit or score a test model."""
    tuning = read_yaml(ROOT / "configs/tuning.yaml")
    require(tuning["seed"] == cfg["seed"], "Tuning seed differs")
    tasks = plan(tuning)
    expected = {}
    originals = {}
    for index, (target, base_name) in enumerate(tasks):
        original = originals.setdefault(target, read_yaml(ROOT / "configs" / f"{target}.yaml"))
        base = next(e for e in original["experiments"] if e["name"] == base_name)
        model = base["model"]
        trials = trial_params(get_default_params(model), base.get("params", {}),
                             tuning["spaces"][model], tuning["seed"] + index)
        for i, patch in enumerate(trials):
            name = f"{base_name}__tune_{i:03d}"
            device = "cuda" if model in {"TabPFN", "MaskCNN", "ResNet18", "MLP"} else "cpu"
            exp = {**base, "params": patch, "name": name}
            params = effective_params(exp, device, False)
            expected[(target, name)] = (base, params, i, device)
    require(len(expected) == cfg["expected_trials"], "Trial plan size differs")
    hashes = {f"{f}_sha256": file_hash(data / f"{f}.csv") for f in ("features", "splits")}
    source_hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / "src").rglob("*.py"))}
    train_hash = file_hash(ROOT / "scripts/train.py")
    dev = df[df.split.eq("development")].set_index(ID)
    rows, records, cohorts = [], {}, {}
    for target, choice in cfg["targets"].items():
        original = originals[target]
        reference = reference_cohort(target, original, data, reference_root)
        reference_df = read_ids(reference) if reference is not None else dev.reset_index()[[ID, "fold"]]
        folders = sorted((tuning_root / target / "full").glob("*/manifest.json"))
        require(bool(folders), f"Missing tuning results for {target}")
        target_count = 0
        for manifest_path in folders:
            campaign = manifest_path.parent
            m = read_json(manifest_path)
            if m.get("config", {}).get("job_type") != "tuning":
                continue
            require(m["target"] == target and not m["smoke"], f"Invalid campaign {campaign}")
            require(m["git_commit"] == cfg["tuning_commit"], f"Unexpected tuning commit {campaign}")
            require(m["seed"] == cfg["seed"] and m["validation_fraction"] == cfg["validation_fraction"] and not m["same_training_rows"], f"Protocol differs {campaign}")
            require(all(m[k] == v for k, v in hashes.items()), f"Dataset hash differs {campaign}")
            require(m["source_hashes"] == source_hashes and m["train_script_sha256"] == train_hash,
                    f"Training source changed since tuning: {campaign}")
            for pkg, v in m["packages"].items():
                if v is not None:
                    require(version(pkg) == v, f"Package version changed: {pkg}")
            require(m["config"]["experiments"][:len(original["experiments"])] == original["experiments"],
                    f"Original benchmark definition differs: {campaign}")
            common = read_ids(campaign / "common_development_ids.csv")
            require(common[ID].is_unique and len(common) == choice["n_development"] == m["N_common"], f"Invalid cohort {campaign}")
            same_cohort(common, reference_df)
            require(set(common[ID]) <= set(dev.index), "Test specimen found in CV")
            cohorts[target] = common
            for name in m["requested"]:
                key = (target, name)
                require(key in expected and key not in records, f"Unexpected or duplicate trial {key}")
                base, params, trial, device = expected[key]
                folder = campaign / name
                require((folder / "complete.json").is_file(), f"Incomplete: {folder}")
                c = read_json(folder / "config.json")
                require(c["target"] == target and c["experiment"] == name and c["campaign"] == campaign.name
                        and c["job_type"] == "tuning" and not c["smoke"] and c["trial"] == trial
                        and c["base_experiment"] == base["name"] and c["model"] == base["model"]
                        and c["features"] == base["features"] and c["cleaning"] == base["cleaning"]
                        and c["device"] == device and c["git_commit"] == cfg["tuning_commit"]
                        and c["seed"] == cfg["seed"] and c["validation_fraction"] == cfg["validation_fraction"]
                        and not c["same_training_rows"] and c["n_common"] == len(common), f"Trial config differs {folder}")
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
                summary = read_json(folder / "summary.json")
                np.testing.assert_allclose(summary["MAE_mean"], mae, rtol=1e-8, atol=1e-9)
                records[key] = {"config": c, "folder": str(folder), "mae": mae}
                rows.append({"target": target, "experiment": name, "campaign": campaign.name,
                             "model": c["model"], "features": c["features"], "MAE_mean": mae,
                             "MAE_std": float(s.MAE.std(ddof=1)), "N": len(p)})
                target_count += 1
        require(target_count == choice["expected_trials"], f"Expected {choice['expected_trials']} trials for {target}, got {target_count}")
        print(f"{target}: {target_count} trials audited", flush=True)
    require(set(records) == set(expected), "Missing tuning trials")
    ranking = pd.DataFrame(rows).sort_values(["target", "MAE_mean", "experiment"])
    winners = {}
    for target, choice in cfg["targets"].items():
        top = ranking[ranking.target.eq(target)].iloc[0]
        require(top.experiment == choice["experiment"] and top.campaign == choice["campaign"], f"Frozen winner differs for {target}")
        np.testing.assert_allclose(top.MAE_mean, choice["cv_mae"], rtol=1e-7, atol=1e-8)
        rec = records[(target, choice["experiment"])]
        c = rec["config"]
        require(all(c[k] == choice[k] for k in ("model", "features", "cleaning")), f"Frozen model differs {target}")
        require(all(c["params"][k] == v for k, v in choice["selected_params"].items()), f"Frozen parameters differ {target}")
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
        # The fitted wrapper includes preprocessing and the restored best network.
        model.model_.to("cpu")
        model.device_ = torch.device("cpu")
        model.device = "cpu"
        path = folder / "model.joblib"
        joblib.dump(model, path)
    return path.name


def evaluate_target(target, rec, cohort, cfg, df, splits, data, folder, wandb_mode):
    c = rec["config"]
    original = read_yaml(ROOT / "configs" / f"{target}.yaml")
    dev = df[df.split.eq("development") & df[ID].isin(cohort[ID])].copy()
    test = df[df.split.eq("test")].copy()
    # Freeze the same availability policy as the original benchmark, not an error-based filter.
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
    # Predeclare all train, inner-validation and test IDs before fitting.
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
                    "n_test":len(test), "n_test_total":702}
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
        # Serialization failure must not erase or trigger re-evaluation of already scored predictions.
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
    p.add_argument("--tuning-root", type=Path, default=ROOT/"results/tuning")
    p.add_argument("--reference-root", type=Path, default=ROOT/"results/cluster")
    p.add_argument("--output", type=Path, default=ROOT/"results/final")
    p.add_argument("--wandb-mode", choices=["online","offline","disabled"], default=os.getenv("WANDB_MODE","online"))
    args = p.parse_args()
    cfg = read_yaml(args.config)
    require(cfg["selection_metric"] == "MAE_mean" and cfg["test_cohort_policy"] == "intersection_of_original_benchmark_eligibility", "Unknown selection or test policy")
    require(set(cfg["targets"]) == {"WL","HL","EL","TL"}, "Expected four targets")
    data = args.data.resolve()
    df, splits = load_data(data)
    ranking, winners, cohorts, hashes = audit(cfg, df, splits, data, args.tuning_root, args.reference_root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {"config":cfg, **hashes, "winners":winners}
    if args.audit:
        ranking.to_csv(output / "tuning_audit.csv", index=False)
        save_json(output / "audit.json", snapshot)
        print(ranking.groupby("target", sort=False).head(1).to_string(index=False))
        print("AUDIT COMPLETE — no test evaluation performed.")
        return
    require((output / "audit.json").exists(), "Run --audit and review it before --run")
    require(read_json(output / "audit.json") == snapshot, "Audit snapshot differs; stop and review")
    require(torch.cuda.is_available(), "Run final evaluation on a GPU node")
    require(not any((output / t).exists() for t in cfg["targets"]), "Final results already exist. Do not repeat test evaluation automatically.")
    # Atomic lock prevents simultaneous final evaluations.
    with (output / "evaluation.lock").open("x", encoding="utf-8") as lock:
        lock.write(str(os.getenv("SLURM_JOB_ID", "local")))
    df = relocate_visual_paths(df, data)
    results = []
    for target, rec in winners.items():
        results.append(evaluate_target(target, rec, cohorts[target], cfg, df, splits, data, output / target, args.wandb_mode))
        pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)
    print("FINAL EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
