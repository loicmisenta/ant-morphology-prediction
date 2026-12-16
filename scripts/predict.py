"""Verify or use the frozen morphology models without fitting them again."""
import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml

from src.features.feature_sets import select_features

ID = "specimen_id"
TARGETS = ("WL", "HL", "EL", "TL")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(path):
    df = pd.read_csv(path, dtype={ID: str}, low_memory=False)
    require(ID in df and df[ID].notna().all() and df[ID].is_unique,
            f"Missing or duplicate specimen IDs: {path}")
    return df


def config_for(folder, target, frozen):
    cfg = read_json(folder / "config.json")
    require(read_json(folder / "complete.json").get("evaluation_complete") is True,
            f"Incomplete final evaluation: {target}")
    require(cfg["target"] == target and cfg["job_type"] == "final_evaluation",
            f"Invalid final configuration: {target}")
    choice = frozen["targets"][target]
    for key in ("experiment", "model", "features", "cleaning"):
        require(cfg[key] == choice[key], f"Frozen configuration differs: {target}/{key}")
    require(all(cfg["params"][k] == v for k, v in choice["selected_params"].items()),
            f"Frozen parameters differ: {target}")
    cols = cfg["feature_columns"]
    require(bool(cols) and len(cols) == len(set(cols)), "Invalid feature order")
    return cfg


def load_model(folder, cfg, device):
    status = read_json(folder / "model_status.json")
    require(status.get("saved") is True, f"Model was not saved: {folder}: {status}")
    filename = status["file"]
    require(Path(filename).name == filename, "Invalid model filename")
    path = folder / filename
    require(path.is_file(), f"Missing model file: {path}")
    # Serialized Python objects must originate from our trusted evaluation job.
    if cfg["model"] == "TabPFN":
        from tabpfn.model_loading import load_fitted_tabpfn_model
        return load_fitted_tabpfn_model(path, device=device)
    if cfg["model"] == "ResNet18":
        import joblib
        model = joblib.load(path)
        model.device = device
        model.device_ = torch.device(device)
        model.model_.to(model.device_).eval()
        return model
    raise ValueError(f"Unsupported frozen model: {cfg['model']}")


def photo_path(value, data):
    if pd.isna(value) or not str(value).strip():
        return None
    raw = str(value).replace("\\", "/")
    parts = raw.split("/")
    # Rebase dataset.py's absolute Windows/Linux paths onto the supplied data root.
    if len(parts) >= 3 and parts[-3:-1] == ["photos", "head"]:
        path = data / "photos" / "head" / parts[-1]
    else:
        path = Path(raw)
        if not path.is_absolute():
            path = data / path
    return path if path.is_file() and path.suffix.lower() == ".npy" else None


def prepare_inputs(df, cfg, data):
    cols = cfg["feature_columns"]
    missing = set(cols) - set(df.columns)
    require(not missing, f"Missing feature columns: {sorted(missing)}")
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric.to_numpy(dtype=np.float32)).all(axis=1)
    paths = None
    if cfg["model"] == "ResNet18":
        require("head_photo_file" in df, "Missing head_photo_file for EL")
        paths = df["head_photo_file"].map(lambda value: photo_path(value, data))
        valid &= paths.notna().to_numpy()
    return numeric, valid, paths


def predict_rows(model, df, cfg, data, strict=False):
    numeric, valid, paths = prepare_inputs(df, cfg, data)
    if strict:
        require(valid.all(), f"Invalid inputs for {cfg['target']}: {(~valid).sum()} rows")
    output = np.full(len(df), np.nan, dtype=float)
    if not valid.any():
        return output, valid
    X = select_features(numeric.loc[valid], cfg["feature_columns"])
    if paths is not None:
        images = np.stack([np.load(p, allow_pickle=False) for p in paths.loc[valid]])
        X = (images, X)
    predictions = np.asarray(model.predict(X), dtype=float).reshape(-1)
    require(len(predictions) == int(valid.sum()) and np.isfinite(predictions).all(),
            "Invalid predictions from loaded model")
    output[valid] = predictions
    return output, valid


def verify(target, folder, cfg, model, df, data, atol, rtol):
    ref = read_table(folder / "test_predictions.csv")
    ids = read_table(folder / "test_ids.csv")
    require(set(ref[ID]) == set(ids[ID]) and len(ref) == cfg["n_test"],
            f"Reference prediction cohort differs: {target}")
    splits = read_table(data / "splits.csv")
    require(set(ref[ID]) <= set(splits.loc[splits["split"].eq("test"), ID]),
            "Reference IDs are not in the held-out split")
    # Reproduce the original order and batch shape; do not fit or score against y_true.
    selected = df.set_index(ID).loc[ref[ID]].reset_index()
    reproduced, _ = predict_rows(model, selected, cfg, data, strict=True)
    original = ref["y_pred"].to_numpy(dtype=float)
    require(np.isfinite(original).all(), "Non-finite reference predictions")
    difference = np.abs(reproduced - original)
    close = np.isclose(reproduced, original, atol=atol, rtol=rtol)
    return {"target": target, "model": cfg["model"], "n": len(ref),
            "mean_abs_difference_mm": float(difference.mean()),
            "max_abs_difference_mm": float(difference.max()),
            "n_outside_tolerance": int((~close).sum()),
            "atol_mm": atol, "rtol": rtol, "passed": bool(close.all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--input", type=Path, help="Preprocessed features CSV; reference lengths not required")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/unified_protocol",
                        help="Root containing arrays (and features/splits in verification mode)")
    parser.add_argument("--models", type=Path, default=ROOT / "data/trained_models")
    parser.add_argument("--config", type=Path, default=None, help="Frozen selection YAML; defaults to final.yaml inside --models, then configs/final.yaml")
    parser.add_argument("--target", choices=(*TARGETS, "all"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--reference", type=Path, help="Independent TARGET/test_predictions.csv and test_ids.csv for --verify")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.reference and not args.verify:
        parser.error("--reference requires --verify")
    require(np.isfinite([args.atol, args.rtol]).all() and min(args.atol, args.rtol) >= 0,
            "Invalid numerical tolerances")
    if args.device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; run inside a GPU allocation")
        if args.verify:
            # The archived V100 predictions used FP32 rather than TF32 convolutions.
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
    data = args.data.resolve()
    config_path = args.config or (args.models / "final.yaml" if (args.models / "final.yaml").is_file() else ROOT / "configs/final.yaml")
    frozen = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    df = read_table(data / "features.csv" if args.verify else args.input)
    require(len(df) > 0, "Empty input")
    targets = TARGETS if args.target == "all" else (args.target,)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.output or ROOT / "results/inference" / f"{'verification' if args.verify else 'predictions'}-{stamp}").resolve()
    # Never write into the frozen evaluation directory or overwrite previous reports.
    model_root = args.models.resolve()
    require(out != model_root and model_root not in out.parents, "Choose an output outside final results")
    reference = args.reference or args.models
    if args.reference is None and model_root == (ROOT / "data/trained_models").resolve():
        reference = ROOT / "data/experiment_artifacts/final"
    if args.verify:
        missing = [reference / t / name for t in targets
                   for name in ("test_ids.csv", "test_predictions.csv")
                   if not (reference / t / name).is_file()]
        if missing:
            parser.error(f"Missing reference file {missing[0]}. Install --artifacts or pass "
                         "--reference PATH to the original predictions. For regenerated scores, "
                         "run scripts/prepare_report.py instead.")
    out.mkdir(parents=True, exist_ok=False)
    report = []
    predictions = df[[ID]].copy()
    for target in targets:
        folder = model_root / target
        model = None
        try:
            cfg = config_for(folder, target, frozen)
            model = load_model(folder, cfg, args.device)
            if args.verify:
                row = verify(target, reference / target, cfg, model, df, data, args.atol, args.rtol)
                print(f"{target}: {'PASS' if row['passed'] else 'FAIL'} | N={row['n']} | max difference={row['max_abs_difference_mm']:.8g} mm", flush=True)
            else:
                values, valid = predict_rows(model, df, cfg, data)
                predictions[f"{target}_pred_mm"] = values
                predictions[f"{target}_status"] = np.where(valid, np.where(values > 0, "ok", "nonpositive_prediction"), "missing_or_invalid_input")
                row = {"target": target, "model": cfg["model"], "n": len(df), "n_predicted": int(valid.sum()), "passed": True}
                print(f"{target}: {valid.sum()}/{len(df)} predictions", flush=True)
            report.append(row)
        except Exception as exc:
            report.append({"target": target, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{target}: FAILED: {type(exc).__name__}: {exc}", flush=True)
            if not args.verify:
                predictions[f"{target}_pred_mm"] = np.nan
                predictions[f"{target}_status"] = "model_or_input_error"
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    pd.DataFrame(report).to_csv(out / ("verification.csv" if args.verify else "coverage.csv"), index=False)
    if not args.verify:
        predictions.to_csv(out / "predictions.csv", index=False)
    passed = all(row["passed"] for row in report)
    print(f"Saved report: {out}", flush=True)
    if args.verify:
        print("ALL REQUESTED MODELS VERIFIED" if passed else "VERIFICATION FAILED — inspect report; do not retrain automatically", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
