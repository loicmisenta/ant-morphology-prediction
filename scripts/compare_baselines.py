"""Evaluate frozen raw baselines on the exact final held-out cohorts.

Never refit the selected models or change their saved predictions.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from train import feature_columns, file_hash
from src.features.feature_sets import select_features
from src.training.benchmark import compute_metrics
from src.training.registry import create_model, get_default_params
from src.training.splits import load_splits
from src.evaluation.metrics import compare_paired_models

ID = "specimen_id"
BASELINES = {
    "WL": ("Median__MAJOR_AXIS__raw", "MajorAxis__MAJOR_AXIS__raw", "Feret__FERET__raw"),
    "HL": ("Median__SIZES__raw", "MajorAxis__MAJOR_AXIS__raw", "Feret__FERET__raw"),
    "EL": ("Median__SIZES__raw",),
    "TL": ("Median__SIZES__raw", "SumLengths__SUM_FERET__raw", "SumLengths__SUM_MAJOR__raw"),
}
EXPECTED = {"WL": (2804, 702), "HL": (2804, 700), "EL": (2593, 633), "TL": (2804, 700)}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(path, dtype={ID: str}, low_memory=False)


def read_ids(path):
    ids = read_csv(path)[ID]
    require(ids.notna().all() and ids.is_unique, f"Invalid IDs: {path}")
    return set(ids)


def check_metrics(pred, saved):
    metrics = compute_metrics(pred.y_true, pred.y_pred)
    for key, value in metrics.items():
        np.testing.assert_allclose(value, saved[key], rtol=1e-5, atol=1e-7)
    return metrics


def target_results(target, df, splits, final, audit):
    folder = final / target
    require(read_json(folder / "complete.json")["evaluation_complete"], f"Incomplete evaluation: {target}")
    cfg = read_json(folder / "config.json")
    frozen = audit["config"]["targets"][target]
    original = audit["winners"][target]["config"]
    for key in ("model", "experiment", "features", "cleaning", "params", "feature_columns"):
        require(cfg[key] == original[key], f"Final config differs from audited winner: {target}/{key}")
    require(cfg["experiment"] == frozen["experiment"] and cfg["cleaning"] == "raw", f"Unexpected winner: {target}")
    fit = read_ids(folder / "fit_ids.csv")
    inner = read_ids(folder / "inner_validation_ids.csv")
    test_ids = read_ids(folder / "test_ids.csv")
    dev = fit | inner
    require(not (fit & inner or dev & test_ids), f"Overlapping cohorts: {target}")
    require((len(dev), len(test_ids)) == EXPECTED[target], f"Cohort size differs: {target}")
    require(len(fit) == cfg["n_fit"] and len(inner) == cfg["n_inner_validation"] and len(test_ids) == cfg["n_test"], f"Config counts differ: {target}")
    require(dev <= set(splits.loc[splits.split.eq("development"), ID]), f"Invalid development IDs: {target}")
    require(test_ids <= set(splits.loc[splits.split.eq("test"), ID]), f"Invalid test IDs: {target}")
    train = df.loc[sorted(dev)]
    test = df.loc[sorted(test_ids)]
    y_train = train[target].to_numpy(dtype=np.float32)
    y_test = test[target].to_numpy(dtype=np.float32)
    require(np.isfinite(y_train).all() and np.isfinite(y_test).all() and (y_train > 0).all() and (y_test > 0).all(), f"Invalid reference lengths: {target}")
    winner = read_csv(folder / "test_predictions.csv")
    require(winner[ID].is_unique and set(winner[ID]) == test_ids, f"Final prediction IDs differ: {target}")
    winner = winner.set_index(ID).loc[test.index].reset_index()
    np.testing.assert_allclose(winner.y_true, y_test, rtol=1e-6, atol=1e-7)
    winner_metrics = check_metrics(winner, read_json(folder / "test_metrics.json"))
    return baseline_results(target, cfg, train, test, winner, winner_metrics)


def baseline_results(target, cfg, train, test, winner, winner_metrics):
    """Compare the same ten baselines for archived or newly generated predictions."""
    dev, test_ids = train.index, test.index
    y_train = train[target].to_numpy(dtype=np.float32)
    y_test = test[target].to_numpy(dtype=np.float32)
    winner_mae = winner_metrics["MAE"]
    rows = [{"target": target, "role": "selected_model", "experiment": cfg["experiment"],
             "model": cfg["model"], "feature_set": cfg["features"], "cleaning": cfg["cleaning"],
             "n_development": len(dev), "n_fit": cfg["n_fit"], "test_coverage": len(test_ids)/702, **winner_metrics}]
    predictions = [winner[[ID, "y_true", "y_pred"]].assign(target=target, experiment=cfg["experiment"], role="selected_model")]
    paired = []
    params_records = []
    original_config = yaml.safe_load((ROOT / "configs" / f"{target}.yaml").read_text(encoding="utf-8"))
    experiments = {e["name"]: e for e in original_config["experiments"]}
    for name in BASELINES[target]:
        exp = experiments[name]
        require(exp.get("cleaning", "raw") == "raw", f"Unexpected baseline cleaning: {name}")
        cols = feature_columns(target, exp["features"])
        X_train = select_features(train, cols)
        X_test = select_features(test, cols)
        params = {**get_default_params(exp["model"]), **exp.get("params", {})}
        model = create_model(exp["model"], **params)
        model.fit(X_train, y_train)
        pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        metrics = compute_metrics(y_test, pred)
        baseline = pd.DataFrame({ID: test.index, "y_true": y_test, "y_pred": pred})
        predictions.append(baseline.assign(target=target, experiment=name, role="baseline"))
        rows.append({"target":target, "role":"baseline", "experiment":name, "model":exp["model"],
                     "feature_set":exp["features"], "cleaning":"raw", "n_development":len(dev),
                     "n_fit":len(dev), "test_coverage":len(test_ids)/702, **metrics})
        pair = compare_paired_models(winner, baseline, id_column=ID)
        require(pair["N_common"] == len(test_ids), f"Unpaired test predictions: {name}")
        paired.append({"target":target, "winner":cfg["experiment"], "baseline":name,
                       "N_common":pair["N_common"], "winner_MAE":pair["MAE_a"], "baseline_MAE":pair["MAE_b"],
                       "MAE_reduction_mm":pair["MAE_b"]-pair["MAE_a"],
                       "MAE_reduction_percent":100*(1-winner_mae/metrics["MAE"]) if metrics["MAE"] > 0 else None,
                       "winner_better_percent":pair["A_better_percent"],
                       "baseline_better_percent":pair["B_better_percent"], "tie_percent":pair["Tie_percent"]})
        params_records.append({"target":target, "experiment":name, "feature_columns":cols, "params":params})
    return rows, predictions, paired, params_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data/processed/unified_protocol")
    parser.add_argument("--final", type=Path, default=ROOT/"results/final")
    parser.add_argument("--output", type=Path, default=ROOT/"results/baselines")
    args = parser.parse_args()
    require(not args.output.exists(), f"Output already exists: {args.output}. Use --output for a separate copy.")
    require(args.output.resolve() != args.final.resolve(), "Do not write to final results")
    audit = read_json(args.final/"audit.json")
    for name in ("features", "splits"):
        require(file_hash(args.data/f"{name}.csv") == audit[f"{name}_sha256"], f"Dataset hash differs: {name}")
    splits = load_splits(args.data/"splits.csv")
    require(splits.split.eq("development").sum() == 2804 and splits.split.eq("test").sum() == 702, "Unexpected historical splits")
    df = read_csv(args.data/"features.csv")
    require(df[ID].notna().all() and df[ID].is_unique and set(df[ID]) == set(splits[ID]), "Invalid feature IDs")
    df = df.set_index(ID)
    rows, predictions, paired, params = [], [], [], []
    for target in BASELINES:
        r, p, c, h = target_results(target, df, splits, args.final, audit)
        rows.extend(r); predictions.extend(p); paired.extend(c); params.extend(h)
        print(f"{target}: {len(c)} baselines validated on {EXPECTED[target][1]} test specimens", flush=True)
    comparison, paired_df = save_baselines(args.output, rows, predictions, paired, params)
    print(comparison[["target", "role", "experiment", "MAE", "RMSE", "MedianRE", "R2", "N"]].to_string(index=False))
    print("\nPaired comparison:")
    print(paired_df[["target", "baseline", "winner_MAE", "baseline_MAE", "MAE_reduction_percent"]].to_string(index=False))
    print(f"\nALL 10 BASELINES EVALUATED — saved to {args.output}")
    print("Frozen final models and predictions unchanged.")


def save_baselines(output, rows, predictions, paired, params):
    comparison = pd.DataFrame(rows)
    paired_df = pd.DataFrame(paired)
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions["error"] = all_predictions.y_pred - all_predictions.y_true
    all_predictions["abs_error"] = all_predictions.error.abs()
    output.mkdir(parents=True, exist_ok=False)
    comparison.to_csv(output/"comparison.csv", index=False)
    paired_df.to_csv(output/"paired_comparison.csv", index=False)
    all_predictions.to_csv(output/"test_predictions.csv", index=False)
    (output/"baseline_configs.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return comparison, paired_df


if __name__ == "__main__":
    main()
