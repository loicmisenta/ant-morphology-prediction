"""Freeze a development-only selection across complete tuning campaigns."""
import argparse
import copy
from pathlib import Path

import yaml

from evaluate import ROOT, audit, discover_campaigns, load_data, read_yaml, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=ROOT / "configs/final.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol")
    parser.add_argument("--tuning-root", type=Path, default=ROOT / "results/tuning")
    parser.add_argument("--reference-root", type=Path, default=ROOT / "results/cluster")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reproducibility/final.yaml")
    parser.add_argument("--expected-trials", type=int, help="Optional expected total to catch missing campaigns")
    args = parser.parse_args()
    require(not args.output.exists(), f"Refusing to overwrite {args.output}")
    require(args.output.resolve() != (ROOT / "configs/final.yaml").resolve(), "Preserve the historical frozen selection")
    cfg = copy.deepcopy(read_yaml(args.template))
    cfg.pop("tuning_commit", None)
    cfg["tuning_campaigns"] = discover_campaigns(args.tuning_root.resolve(), cfg["targets"])
    data = args.data.resolve()
    df, splits = load_data(data)
    ranking, winners, _, _ = audit(cfg, df, splits, data, args.tuning_root.resolve(),
                                   args.reference_root.resolve(), verify_winners=False)
    if args.expected_trials is not None:
        require(len(ranking) == args.expected_trials, f"Expected {args.expected_trials} trials, found {len(ranking)}")
    cfg["expected_trials"] = len(ranking)
    for target, choice in cfg["targets"].items():
        rec = winners[target]
        c = rec["config"]
        choice.update(expected_trials=int(ranking.target.eq(target).sum()),
                      experiment=c["experiment"], campaign=c["campaign"], model=c["model"],
                      features=c["features"], cleaning=c["cleaning"], cv_mae=rec["mae"],
                      selected_params=c["params"], git_commit=c["git_commit"])
    cfg["test_status"] = "Historical test set previously evaluated; revised selection is CV-only."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(ranking.groupby("target", sort=False).head(1).to_string(index=False))
    print(f"Frozen {len(ranking)} development trials to {args.output}")
    print("No test predictions or test metrics were read or produced.")


if __name__ == "__main__":
    main()
