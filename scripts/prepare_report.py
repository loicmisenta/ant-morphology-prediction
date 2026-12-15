"""Rebuild figure inputs from processed data and fitted models without retraining winners."""
import argparse
import gc
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from compare_baselines import BASELINES, EXPECTED, baseline_results, save_baselines
from evaluate import eligible
from predict import ID, ROOT, config_for, load_model, predict_rows, read_table, require
from train import relocate_visual_paths
from tune import historical_config
from src.training.benchmark import compute_metrics
from src.training.splits import attach_splits, load_splits


def cohort(frame, target):
    """Intersect the historical catalogue on each split, including positive labels."""
    ids = set(frame[ID])
    seen = set()
    for exp in historical_config(target)["experiments"]:
        key = (exp["model"], exp["features"])
        if key not in seen:
            selected, _, _ = eligible(frame, target, exp)
            ids.intersection_update(selected[ID])
            seen.add(key)
    return frame[frame[ID].isin(ids)].sort_values(ID).reset_index(drop=True)


def build(args, output):
    data = args.data.resolve()
    frame = read_table(data / "features.csv")
    splits = load_splits(data / "splits.csv")
    require(set(frame[ID]) == set(splits[ID]), "Feature and split IDs differ")
    frame = relocate_visual_paths(attach_splits(frame, splits), data)
    frozen = yaml.safe_load((args.models / "final.yaml").read_text(encoding="utf-8"))
    published = pd.read_csv(ROOT / "results/final/comparison.csv").set_index("target")
    comparison = published.copy()
    rows, predictions, pairs, params = [], [], [], []
    for target in BASELINES:
        folder = args.models / target
        cfg = config_for(folder, target, frozen)
        require(cfg["experiment"] == published.loc[target, "experiment"], "Different model selection")
        selected = cohort(frame, target)
        train = selected[selected.split.eq("development")].set_index(ID)
        test = selected[selected.split.eq("test")].reset_index(drop=True)
        require((len(train), len(test)) == EXPECTED[target], f"Unexpected cohort for {target}")
        require(len(test) == cfg["n_test"] and len(train) == cfg["n_fit"] + cfg["n_inner_validation"],
                f"Model sample counts differ for {target}")
        model = load_model(folder, cfg, args.device)
        values, _ = predict_rows(model, test, cfg, data, strict=True)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        winner = test[[ID]].assign(model=cfg["model"], split="test",
                                   y_true=test[target].astype(np.float32).astype(float), y_pred=values)
        winner["error"] = winner.y_pred - winner.y_true
        winner["abs_error"] = winner.error.abs()
        metrics = compute_metrics(winner.y_true, winner.y_pred)
        for key, value in metrics.items():
            comparison.loc[target, key] = value
        dest = output / "final" / target
        dest.mkdir(parents=True)
        winner.to_csv(dest / "test_predictions.csv", index=False)
        winner[[ID]].to_csv(dest / "test_ids.csv", index=False)
        parts = baseline_results(target, cfg, train, test.set_index(ID), winner, metrics)
        for accum, part in zip((rows, predictions, pairs, params), parts):
            accum.extend(part)
        print(f"{target}: N={len(test)}, MAE={metrics['MAE']:.6f} mm "
              f"(published {published.loc[target, 'MAE']:.6f})", flush=True)
    comparison.to_csv(output / "final/comparison.csv")
    save_score_comparison(published, comparison, output)
    save_baselines(output / "baselines_final", rows, predictions, pairs, params)


def save_score_comparison(published, comparison, output):
    scores = pd.DataFrame({"N": comparison.N, "published_MAE_mm": published.MAE,
                           "recomputed_MAE_mm": comparison.MAE,
                           "difference_mm": comparison.MAE - published.MAE})
    scores.to_csv(output / "score_comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol")
    parser.add_argument("--models", type=Path, default=ROOT / "data/trained_models")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "results/report_inputs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new --output directory to preserve previous results.")
    if args.device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "report"
        build(args, stage)
        stage.rename(args.output)
    print(f"Report inputs saved to {args.output}")


if __name__ == "__main__":
    main()
