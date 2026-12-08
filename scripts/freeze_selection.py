"""Freeze a fresh development-only tuning campaign using the existing full audit.

The historical configs/final.yaml is a template and remains unchanged.
Never read final test predictions or metrics in this script.
"""
import argparse
import copy
import math
from pathlib import Path

import pandas as pd
import yaml

from evaluate import ROOT, audit, load_data, read_json, read_yaml, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=ROOT / "configs/final.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol")
    parser.add_argument("--tuning-root", type=Path, default=ROOT / "results/tuning")
    parser.add_argument("--reference-root", type=Path, default=ROOT / "results/cluster")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reproducibility/final.yaml")
    args = parser.parse_args()
    require(not args.output.exists(), f"Refusing to overwrite {args.output}")
    cfg = copy.deepcopy(read_yaml(args.template))
    commits = set()
    for target, choice in cfg["targets"].items():
        candidates = []
        seen = set()
        for manifest in sorted((args.tuning_root / target / "full").glob("*/manifest.json")):
            m = read_json(manifest)
            if m.get("config", {}).get("job_type") != "tuning":
                continue
            require(m["target"] == target and not m["smoke"], f"Invalid campaign: {manifest}")
            commits.add(m["git_commit"])
            for name in m["requested"]:
                require(name not in seen, f"Duplicate trial: {target}/{name}")
                seen.add(name)
                folder = manifest.parent / name
                require((folder / "complete.json").is_file(), f"Incomplete trial: {folder}")
                c = read_json(folder / "config.json")
                scores = pd.read_csv(folder / "cv_scores.csv")
                require(len(scores) == 5 and set(scores.fold) == set(range(5)), f"Invalid folds: {folder}")
                mae = float(scores.MAE.mean())
                require(math.isfinite(mae) and scores.MAE.notna().all(), f"Invalid scores: {folder}")
                candidates.append((mae, name, c, manifest.parent.name))
        require(len(candidates) == choice["expected_trials"], f"Unexpected trial count: {target}")
        mae, name, c, campaign = min(candidates, key=lambda row: (row[0], row[1]))
        choice.update(experiment=name, campaign=campaign, model=c["model"],
                      features=c["features"], cleaning=c["cleaning"],
                      cv_mae=mae, selected_params=c["params"])
    require(len(commits) == 1 and all(commits), "Use one committed training revision for the full campaign")
    cfg["tuning_commit"] = commits.pop()
    # The original evaluator verifies all planned trials, source and data hashes,
    # package versions, development cohorts, predictions, scores and histories.
    df, splits = load_data(args.data)
    ranking, _, _, _ = audit(cfg, df, splits, args.data, args.tuning_root, args.reference_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(ranking.groupby("target", sort=False).head(1).to_string(index=False))
    print(f"Frozen development-only selection saved to {args.output}")
    print("No test predictions or test metrics were read or produced.")


if __name__ == "__main__":
    main()
