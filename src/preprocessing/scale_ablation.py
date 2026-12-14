"""Paired scale calibration study on manually annotated photographs."""

import math
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .scale_extraction import (
    CONFIGS,
    CSV_COLUMNS,
    DEFAULT_BOUNDS,
    DEFAULT_PRIOR_OTHER,
    DEFAULT_WEAK_FACTOR,
    PATTERN_COLLECTION,
    UNIT_TO_MM,
    calibrate,
    extract_with_config,
    image_index,
    is_usual,
    make_reader,
    vote_from_readings,
)

SCALE_REVIEW_THRESHOLD = 0.10  # same value as in preprocessing_wl.ipynb
BAR_TOLERANCE = 0.05  # bar length within 5 % of the manual length = bar correct
LEGEND_TOLERANCE = 1e-3  # legend value equal to the manual 'scale' (in mm)
ERROR_LEVELS = (0.02, 0.05, 0.10, 0.25)
N_BOOTSTRAP = 2000
RANDOM_SEED = 0

CONFIG_LABELS = {
    "A_basic": "A: basic",
    "B_fallback": "B: + fallback OCR",
    "C_full": "C: full pipeline",
}
CONFIG_COLORS = {"A_basic": "#257de0", "B_fallback": "#f47230", "C_full": "#00b894"}


def require_unique(df, column, label):
    duplicated = df[column][df[column].duplicated(keep=False)]
    if len(duplicated):
        raise ValueError(
            f"{label}: {duplicated.nunique()} duplicated values in '{column}', "
            f"e.g. {duplicated.unique()[:5].tolist()}"
        )


def read_annotations(annotation_file, image_paths, limit, output):
    annotations = pd.read_csv(annotation_file, sep=r"\s+", index_col=0)
    annotations.index.name = "image_filename"
    annotations = annotations.reset_index()
    annotations["image_stem"] = annotations["image_filename"].str.replace(
        r"\.[^.]+$", "", regex=True
    )
    require_unique(annotations, "image_stem", "manual annotations")

    # Compute the Euclidean distance between the two scale bar endpoints.
    annotations["bar_px_manual"] = np.hypot(
        annotations["X2_scale"] - annotations["X1_scale"],
        annotations["Y2_scale"] - annotations["Y1_scale"],
    )
    manual_valid = (
        np.isfinite(annotations["scale"])
        & annotations["scale"].gt(0)
        & np.isfinite(annotations["bar_px_manual"])
        & annotations["bar_px_manual"].gt(0)
    )
    annotations["manual_valid"] = manual_valid
    annotations["mm_per_px_manual"] = annotations["scale"] / annotations[
        "bar_px_manual"
    ].where(manual_valid)

    files_by_stem = {path.stem.lower(): name for name, path in image_paths.items()}
    if len(files_by_stem) != len(image_paths):
        raise ValueError("Ambiguous image stems for manual annotations")
    annotations["file"] = annotations["image_stem"].str.lower().map(files_by_stem)
    annotations["collection"] = (
        annotations["image_stem"]
        .str.extract(PATTERN_COLLECTION, flags=re.IGNORECASE)[0]
        .str.lower()
        .fillna("unknown")
    )

    missing = annotations[annotations["file"].isna()]
    invalid = annotations[annotations["file"].notna() & ~annotations["manual_valid"]]
    evaluated = annotations[
        annotations["file"].notna() & annotations["manual_valid"]
    ].copy()
    if limit:
        evaluated = evaluated.head(limit)
    evaluated = evaluated.reset_index(drop=True)

    print(f"Annotations read:                 {len(annotations)}")
    print(f"Image file not found:             {len(missing)}")
    print(f"Invalid manual scale (excluded):  {len(invalid)}")
    print(f"Images evaluated:                 {len(evaluated)}")
    if len(missing):
        print("Not found, e.g.:", missing["image_filename"].head(5).tolist())

    if evaluated.empty:
        raise ValueError("No valid matched annotations")

    def collection_of(names):
        return (
            pd.Series(names)
            .str.extract(PATTERN_COLLECTION, flags=re.IGNORECASE)[0]
            .str.lower()
            .fillna("unknown")
        )

    # Full dataset
    full = collection_of(list(image_paths)).value_counts()

    # Annotated subset
    ann = annotations.set_index("image_filename")
    annotated = collection_of(ann.index.astype(str)).value_counts()

    counts = pd.DataFrame({"full": full, "annotated": annotated}).fillna(0).astype(int)
    counts = counts.sort_values("full", ascending=False)
    counts["full_%"] = 100 * counts["full"] / counts["full"].sum()
    counts["annotated_%"] = 100 * counts["annotated"] / counts["annotated"].sum()

    counts.to_csv(output / "collection_coverage.csv")
    return evaluated


def score(auto, evaluated, output):
    table = auto.merge(
        evaluated[
            [
                "file",
                "image_stem",
                "collection",
                "scale",
                "bar_px_manual",
                "mm_per_px_manual",
            ]
        ],
        left_on="image",
        right_on="file",
        how="left",
        validate="many_to_one",
    ).drop(columns="file")

    table["scale_valid"] = np.isfinite(table["mm_per_px"]) & table["mm_per_px"].gt(0)
    table["mm_per_px"] = table["mm_per_px"].where(table["scale_valid"])
    table["scale_relative_error"] = (
        table["mm_per_px"] / table["mm_per_px_manual"] - 1
    ).abs()
    table["correct"] = table["scale_relative_error"].le(SCALE_REVIEW_THRESHOLD)
    table["scale_ocr_review"] = table["comments"].str.contains(
        r"assum|correct|please check|\bweak\b", case=False, regex=True, na=False
    )

    legend_mm = table["number"] * table["unit"].map(UNIT_TO_MM)
    table["legend_read"] = legend_mm.notna() & legend_mm.gt(0)
    table["legend_correct"] = (legend_mm / table["scale"] - 1).abs() <= LEGEND_TOLERANCE
    table["bar_found"] = table["bar_px"].notna() & table["bar_px"].gt(0)
    table["bar_relative_error"] = (table["bar_px"] / table["bar_px_manual"] - 1).abs()
    table["bar_correct"] = table["bar_relative_error"].le(BAR_TOLERANCE)

    def outcome(r):
        if r["correct"]:
            return "correct"
        if not r["legend_read"]:
            return "legend not read"
        legend_bad = not r["legend_correct"]
        bar_bad = not r["bar_correct"]
        if not r["bar_found"]:
            return "legend wrong + no bar" if legend_bad else "bar not found"
        if legend_bad and bar_bad:
            return "legend + bar wrong"
        if legend_bad:
            return "legend wrong"
        if bar_bad:
            return "bar wrong"
        return (
            "small errors add up"  # both within tolerance, product above the threshold
        )

    table["outcome"] = table.apply(outcome, axis=1)
    table["config_label"] = table["config"].map(CONFIG_LABELS)
    table.to_csv(output / "ablation_per_image.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {output / 'ablation_per_image.csv'}")
    return table


def summarize(table, evaluated, output):
    rng = np.random.default_rng(RANDOM_SEED)
    n_images = len(evaluated)
    boot_idx = rng.integers(0, n_images, size=(N_BOOTSTRAP, n_images))

    def by_config(name):
        return table[table["config"] == name].set_index("image").loc[evaluated["file"]]

    def ci(values):
        if not np.isfinite(values).any():
            return "N/A"
        lo, hi = np.nanpercentile(values, [2.5, 97.5])
        return f"[{lo:.1%}, {hi:.1%}]"

    summary = []
    for name in CONFIGS:
        d = by_config(name)
        ok = d["correct"].to_numpy(dtype=float)
        err = d["scale_relative_error"].to_numpy(dtype=float)
        boot_acc = ok[boot_idx].mean(axis=1)
        with warnings.catch_warnings():  # resamples where no factor was produced
            warnings.simplefilter("ignore", RuntimeWarning)
            boot_med = np.nanmedian(err[boot_idx], axis=1)
        rec = {
            "configuration": CONFIG_LABELS.get(name, name),
            "images": n_images,
            "factor produced": d["scale_valid"].mean(),
            f"correct (<= {SCALE_REVIEW_THRESHOLD:.0%})": ok.mean(),
            "95% CI correct": ci(boot_acc),
            "median rel. error (factor produced)": np.nanmedian(err)
            if np.isfinite(err).any()
            else np.nan,
            "95% CI median": ci(boot_med),
        }
        for lvl in ERROR_LEVELS:
            rec[f"err <= {lvl:.0%}"] = (err <= lvl).mean()
        rec.update(
            {
                "legend read": d["legend_read"].mean(),
                "legend correct": d["legend_correct"].mean(),
                "bar found": d["bar_found"].mean(),
                f"bar within {BAR_TOLERANCE:.0%}": d["bar_correct"].mean(),
                "used vote": d["legend_source"].eq("vote").mean(),
                "flagged for review": d["scale_ocr_review"].mean(),
                "wrong but not flagged": (
                    ~d["correct"] & d["scale_valid"] & ~d["scale_ocr_review"]
                ).mean(),
                "median time / image (s)": d["time_s"].median(),
                "total time (min)": d["time_s"].sum() / 60,
            }
        )
        summary.append(rec)

    summary = pd.DataFrame(summary).set_index("configuration")
    summary.to_csv(output / "ablation_summary.csv", encoding="utf-8-sig")

    def mcnemar_exact(n_fixed, n_broken):
        n = n_fixed + n_broken
        if n == 0:
            return 1.0
        k = min(n_fixed, n_broken)
        p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        return min(1.0, p)

    names = list(CONFIGS)
    pairs = [
        (names[i], names[j])
        for i in range(len(names))
        for j in range(i + 1, len(names))
    ]
    paired = []
    for a, b in pairs:
        ok_a = by_config(a)["correct"].to_numpy()
        ok_b = by_config(b)["correct"].to_numpy()
        fixed = int((~ok_a & ok_b).sum())
        broken = int((ok_a & ~ok_b).sum())
        diff = ok_b.astype(float)[boot_idx].mean(1) - ok_a.astype(float)[boot_idx].mean(
            1
        )
        lo, hi = np.percentile(diff, [2.5, 97.5])
        paired.append(
            {
                "comparison": f"{CONFIG_LABELS.get(b, b)}  vs  {CONFIG_LABELS.get(a, a)}",
                "both correct": int((ok_a & ok_b).sum()),
                "fixed": fixed,
                "broken": broken,
                "both wrong": int((~ok_a & ~ok_b).sum()),
                "accuracy gain": f"{ok_b.mean() - ok_a.mean():+.1%}",
                "95% CI": f"[{lo:+.1%}, {hi:+.1%}]",
                "McNemar p": f"{mcnemar_exact(fixed, broken):.3g}",
            }
        )

    pd.DataFrame(paired).to_csv(output / "paired_comparisons.csv", index=False)
    outcome_order = [
        "correct",
        "legend not read",
        "legend wrong",
        "bar not found",
        "bar wrong",
        "legend + bar wrong",
        "legend wrong + no bar",
        "small errors add up",
    ]
    outcomes = (
        table.groupby("config")["outcome"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(index=list(CONFIGS), columns=outcome_order, fill_value=0)
    )
    outcomes.index = [CONFIG_LABELS.get(i, i) for i in outcomes.index]
    outcomes = outcomes.loc[:, outcomes.sum() > 0]
    outcomes.to_csv(output / "outcomes.csv")

    # Where the legend value comes from, and how often each source is right
    source = (
        table.assign(legend_source=table["legend_source"].replace("", "none"))
        .groupby(["config_label", "legend_source"])
        .agg(
            images=("image", "size"),
            correct=("correct", "mean"),
            legend_correct=("legend_correct", "mean"),
        )
    )

    source.to_csv(output / "legend_sources.csv")
    per_collection = (
        table.groupby(["collection", "config"])["correct"]
        .mean()
        .unstack()
        .reindex(columns=list(CONFIGS))
    )
    per_collection.columns = [CONFIG_LABELS.get(c, c) for c in per_collection.columns]
    per_collection.insert(0, "images", evaluated["collection"].value_counts())
    per_collection = per_collection.sort_values("images", ascending=False)
    per_collection.to_csv(output / "ablation_per_collection.csv", encoding="utf-8-sig")
    wide = table.pivot(
        index="image",
        columns="config",
        values=["correct", "number", "unit", "bar_px", "scale_relative_error"],
    )
    base = evaluated.set_index("file")[["scale", "bar_px_manual"]]

    def changed(a, b, kind):
        ok_a, ok_b = wide[("correct", a)], wide[("correct", b)]
        mask = (~ok_a & ok_b) if kind == "fixed" else (ok_a & ~ok_b)
        cols = {}
        for name in (a, b):
            cols[f"{name}: reading"] = (
                wide[("number", name)].map(lambda v: f"{v:g}" if pd.notna(v) else "-")
                + " "
                + wide[("unit", name)].fillna("").astype(str)
            )
            cols[f"{name}: bar px"] = wide[("bar_px", name)]
            cols[f"{name}: rel. error"] = wide[("scale_relative_error", name)].map(
                lambda v: f"{v:.1%}" if pd.notna(v) else "no factor"
            )
        out = pd.DataFrame(cols).join(base)
        return out[mask.reindex(out.index).fillna(False).astype(bool)]

    for a, b in pairs:
        for kind in ("fixed", "broken"):
            df = changed(a, b, kind)
            df.to_csv(output / f"{a}_to_{b}_{kind}.csv")
    print(summary.to_string())
    return summary


def plot_results(table, summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_images = table["image"].nunique()

    def by_config(name):
        return table.loc[table["config"] == name]

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )
    labels = [CONFIG_LABELS.get(n, n) for n in CONFIGS]
    colors = [CONFIG_COLORS.get(n, "#7f7f7f") for n in CONFIGS]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # (a) success rates per stage
    metrics = [
        "legend correct",
        f"bar within {BAR_TOLERANCE:.0%}",
        f"correct (<= {SCALE_REVIEW_THRESHOLD:.0%})",
    ]
    x = np.arange(len(metrics))
    width = 0.8 / len(CONFIGS)
    ax = axes[0]
    for k, (name, label, color) in enumerate(zip(CONFIGS, labels, colors)):
        vals = summary.loc[label, metrics].to_numpy(dtype=float)
        bars = ax.bar(
            x + (k - (len(CONFIGS) - 1) / 2) * width,
            vals,
            width * 0.92,
            color=color,
            label=label,
        )
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], fontsize=8, padding=2)
    ax.set_xticks(x, ["legend value", "bar length", "scale factor"])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel(f"share of the {n_images} annotated images")
    ax.set_title("(a) Correct at each stage")
    ax.grid(axis="x", visible=False)

    # (b) cumulative distribution of the relative error (failures sit at +inf)
    ax = axes[1]
    grid = np.logspace(-4, 1, 400)
    for name, label, color in zip(CONFIGS, labels, colors):
        err = by_config(name)["scale_relative_error"].fillna(np.inf).to_numpy()
        ax.plot(grid, [(err <= g).mean() for g in grid], color=color, lw=2, label=label)
    ax.axvline(SCALE_REVIEW_THRESHOLD, color="0.4", ls="--", lw=1)
    ax.text(
        SCALE_REVIEW_THRESHOLD * 1.1, 0.03, f"{SCALE_REVIEW_THRESHOLD:.0%}", color="0.3"
    )
    ax.set_xscale("log")
    ax.set_xlabel("relative error of mm_per_px (log scale)")
    ax.set_ylabel("share of images with error <= x")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 1)
    ax.set_title("(b) Error distribution (images without a factor never count)")

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=len(CONFIGS),
        frameon=False,
        bbox_to_anchor=(0.5, 0),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output / "ablation_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # Automatic vs manual factor, one panel per configuration
    fig, axes = plt.subplots(
        1, len(CONFIGS), figsize=(4.6 * len(CONFIGS), 4.4), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes)
    lims = table[["mm_per_px", "mm_per_px_manual"]].stack()
    lims = (lims[lims > 0].min() / 2, lims.max() * 2)
    for ax, name in zip(axes, CONFIGS):
        d = by_config(name)
        ok = d["correct"]
        ax.scatter(
            d.loc[ok, "mm_per_px_manual"],
            d.loc[ok, "mm_per_px"],
            s=14,
            color=CONFIG_COLORS.get(name, "#7f7f7f"),
            alpha=0.7,
            label="correct",
        )
        ax.scatter(
            d.loc[~ok, "mm_per_px_manual"],
            d.loc[~ok, "mm_per_px"],
            s=22,
            facecolors="none",
            edgecolors="#c0392b",
            lw=1,
            label="wrong",
        )
        ax.plot(lims, lims, color="0.4", lw=1)
        for f in (1 - SCALE_REVIEW_THRESHOLD, 1 + SCALE_REVIEW_THRESHOLD):
            ax.plot(lims, np.array(lims) * f, color="0.6", lw=0.8, ls="--")
        n_missing = int((~d["scale_valid"]).sum())
        ax.set_title(
            f"{CONFIG_LABELS.get(name, name)}\n({n_missing} images without a factor)"
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("manual mm/px")
    axes[0].set_ylabel("automatic mm/px")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "ablation_scatter.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
        }
    )

    fig, ax = plt.subplots(figsize=(3.4, 2.3))  # one column width
    grid = np.logspace(-4, 1, 400)
    for name in CONFIGS:
        # images without a factor get an infinite error, so they never reach the curve
        err = by_config(name)["scale_relative_error"].fillna(np.inf).to_numpy()
        ax.plot(
            grid,
            [(err <= g).mean() for g in grid],
            color=CONFIG_COLORS.get(name, "#7f7f7f"),
            lw=1.3,
            label=CONFIG_LABELS.get(name, name),
        )

    ax.axvline(SCALE_REVIEW_THRESHOLD, color="0.4", ls="--", lw=0.8)
    ax.text(
        SCALE_REVIEW_THRESHOLD * 1.15,
        0.04,
        f"{SCALE_REVIEW_THRESHOLD:.0%}",
        color="0.3",
        fontsize=7,
    )
    ax.set_xscale("log")
    ax.set_xlabel("relative error of $s$ (log scale)")
    ax.set_ylabel("share of images with error ≤ x")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", handlelength=1.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(
        output / "ablation_error_curve.pdf", bbox_inches="tight"
    )  # vector, sharp in Overleaf
    fig.savefig(output / "ablation_error_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def sensitivity(evaluated, table, image_paths, ocr_cache, output):
    c_ref = table[table["config"] == "C_full"].set_index("image").loc[evaluated["file"]]
    vote_files = [f for f in evaluated["file"] if "readings" in ocr_cache[f]]
    vote_cache = {f: ocr_cache[f]["readings"] for f in vote_files}
    manual = evaluated.set_index("file")["mm_per_px_manual"]

    def c_correct(
        files,
        prior_other=DEFAULT_PRIOR_OTHER,
        weak_factor=DEFAULT_WEAK_FACTOR,
        bounds=DEFAULT_BOUNDS,
    ):
        out = {}
        for f in files:
            img = cv2.imread(str(image_paths[f]))
            gray = None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ocr = ocr_cache[f]
            if f in vote_cache:
                ocr = dict(
                    ocr,
                    vote=vote_from_readings(
                        vote_cache[f], prior_other, weak_factor, bounds
                    ),
                )
            row = extract_with_config(gray, f, ocr, CONFIGS["C_full"], bounds)
            mmpp = pd.to_numeric(row["mm_per_px"], errors="coerce")
            out[f] = bool(
                np.isfinite(mmpp)
                and mmpp > 0
                and abs(mmpp / manual[f] - 1) <= SCALE_REVIEW_THRESHOLD
            )
        return pd.Series(out, dtype=bool)

    def accuracy_with(changed_correct):
        flags = c_ref["correct"].copy()
        flags.loc[changed_correct.index] = changed_correct
        return flags.mean(), flags

    base_acc, flags = accuracy_with(c_correct(vote_files))
    if not flags.equals(c_ref["correct"]):
        raise ValueError("Default vote weights did not reproduce configuration C")
    print(
        f"C with the default constants: {base_acc:.1%} (original run: {c_ref['correct'].mean():.1%})"
    )

    PRIOR_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # 1.0 = no prior
    WEAK_GRID = [0.1, 0.3, 0.6, 1.0]  # 1.0 = weak readings count fully
    rows = []
    for p in PRIOR_GRID:
        for w in WEAK_GRID:
            acc, flags = accuracy_with(
                c_correct(vote_files, prior_other=p, weak_factor=w)
            )
            changed = int((flags != c_ref["correct"]).sum())
            rows.append(
                {
                    "prior weight (others)": p,
                    "weak-reading weight": w,
                    "accuracy C": acc,
                    "images changed vs default": changed,
                }
            )
    weights_grid = pd.DataFrame(rows)
    weights_grid.to_csv(output / "sensitivity_vote_weights.csv", index=False)

    # Sensitivity of C to the plausible width bounds (all annotated images)
    BOUNDS_GRID = [(0.1, 50), (0.05, 100), (0.2, 30), (0.5, 20), (0.01, 1000)]
    all_files = list(evaluated["file"])
    rows = []
    for b in BOUNDS_GRID:
        flags = c_correct(all_files, bounds=b)
        rows.append(
            {
                "bounds (mm)": f"{b[0]:g}-{b[1]:g}",
                "accuracy C": flags.mean(),
                "images changed vs default": int((flags != c_ref["correct"]).sum()),
            }
        )
    bounds_grid = pd.DataFrame(rows)
    bounds_grid.to_csv(output / "sensitivity_width_bounds.csv", index=False)

    widths = pd.DataFrame(
        {
            "image": evaluated["file"],
            "collection": evaluated["collection"],
            "usual_legend": evaluated["scale"].map(is_usual),
            "width_mm": evaluated["file"].map(lambda f: ocr_cache[f]["width_px"])
            * evaluated["mm_per_px_manual"],
        }
    )
    widths["plausible"] = widths.width_mm.between(*DEFAULT_BOUNDS)
    widths.to_csv(output / "manual_widths.csv", index=False)


def analyze(data_root: Path, output: Path, device="auto", limit=None):
    root, paths = image_index(data_root)
    output.mkdir(parents=True, exist_ok=False)
    evaluated = read_annotations(root / "WL_digitalized.txt", paths, limit, output)
    reader = make_reader(device)
    rows = []
    cache = {}
    for index, filename in enumerate(evaluated["file"], 1):
        results, cache[filename] = calibrate(paths[filename], reader, CONFIGS)
        rows.extend(results)
        if index % 10 == 0:
            print(f"OCR: {index}/{len(evaluated)}", flush=True)
    auto = pd.DataFrame(rows)
    for c in ["number", "bar_px", "px_per_mm", "mm_per_px"]:
        auto[c] = pd.to_numeric(auto[c], errors="coerce")

    # One CSV per configuration, same columns as the extraction script
    for name in CONFIGS:
        auto.loc[auto["config"] == name, CSV_COLUMNS].to_csv(
            output / f"scale_results_{name}.csv", index=False, encoding="utf-8-sig"
        )
    print(
        f"Rows: {len(auto)}  ({len(evaluated)} images x {len(CONFIGS)} configurations)"
    )

    table = score(auto, evaluated, output)
    summary = summarize(table, evaluated, output)
    plot_results(table, summary, output)
    sensitivity(evaluated, table, paths, cache, output)
