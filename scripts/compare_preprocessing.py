"""Check regenerated preprocessing outputs against the archived dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ID = "specimen_id"


def read_table(folder, name):
    frame = pd.read_csv(folder / name, dtype={ID: str}, low_memory=False)
    if frame[ID].isna().any():
        raise ValueError(f"{folder / name}: missing specimen ID")
    if name == "errors.csv":
        return frame.sort_values(list(frame)).reset_index(drop=True)
    frame = frame.set_index(ID, verify_integrity=True).sort_index()
    # Archives contain absolute Windows paths. Compare the portable path suffix.
    for column in frame:
        if column.endswith(("_file", "_path")):
            depth = 3 if column.endswith("_file") else 2
            frame[column] = frame[column].map(
                lambda value, depth=depth: "/".join(
                    str(value).replace("\\", "/").split("/")[-depth:]
                ),
                na_action="ignore",
            )
    return frame


def compare(reference, rebuilt):
    if reference.resolve() == rebuilt.resolve():
        raise ValueError("Choose two different dataset directories")
    issues = []
    for name in ("splits.csv", "metadata_quality.csv", "features.csv", "errors.csv"):
        left, right = (read_table(folder, name) for folder in (reference, rebuilt))
        if set(left.columns) != set(right.columns) or not left.index.equals(
            right.index
        ):
            raise ValueError(
                f"{name}: specimen IDs or columns differ: {left.shape} vs {right.shape}"
            )
        changed = []
        for column in left:
            a, b = left[column], right[column]
            if a.equals(b):
                continue
            if (
                all(pd.api.types.is_numeric_dtype(s) for s in (a, b))
                and column != "fold"
                and np.allclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=True)
            ):
                continue
            changed.append(column)
        print(f"{name}: {len(left)} rows, {len(changed)} differing columns", flush=True)
        if changed:
            issues.append(f"{name}: {changed[:10]}")

    def arrays(folder):
        return {
            path.relative_to(folder)
            for part in ("masks", "photos")
            for path in (folder / part).rglob("*.npy")
        }

    original, generated = arrays(reference), arrays(rebuilt)
    if not original or original != generated:
        raise ValueError(
            f"Array inventory differs or is empty: {len(original)} vs {len(generated)}"
        )

    def matches(path):
        a, b = reference / path, rebuilt / path
        # Each project array is at most 3 x 224 x 224 bytes plus its .npy header.
        if a.read_bytes() == b.read_bytes():
            return True
        x, y = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
        return x.dtype == y.dtype and np.array_equal(x, y)

    different = []
    paths = sorted(original)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), 2000):
            batch = paths[start : start + 2000]
            different.extend(
                p for p, ok in zip(batch, pool.map(matches, batch)) if not ok
            )
            print(f"Compared {start + len(batch)}/{len(paths)} arrays", flush=True)
    print(f"Visual arrays: {len(original)} checked, {len(different)} different")
    if different:
        issues.append(f"Array differences: {different[:3]}")
    if issues:
        raise ValueError("Preprocessing mismatch: " + " | ".join(issues))
    print("Preprocessing comparison passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "data/processed/unified_protocol"
    )
    parser.add_argument("--rebuilt", type=Path, default=ROOT / "data/processed/rebuilt")
    args = parser.parse_args()
    compare(args.reference, args.rebuilt)
