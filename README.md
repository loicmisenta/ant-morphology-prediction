# Ant morphology prediction

This machine learning project aims to automate the measurement of ant morphology from photographs and anatomical segmentation masks. Instead of manually measuring each specimen, we extract geometric and shape descriptors from the segmented body parts and train regression models to predict four anatomical lengths in millimetres: Weber's length (WL), head length (HL), eye length (EL) and total length (TL).

The pipeline combines physical scale calibration, image preprocessing, handcrafted features and machine learning. It compares geometric baselines, classical regressors, tree ensembles, neural networks and the tabular foundation model TabPFN. For eye length, we also use a ResNet18 model combining head photographs with numerical features.

## Results

The dataset contains 3,506 specimens (2,804 development, 702 historical test).
The completed campaign includes 262 benchmark configurations and 264 tuning
trials. Selection uses mean five-fold development MAE only.

| Target | Selected model | CV MAE (mm) | Test MAE (mm) | Test R² | Test N |
|---|---|---:|---:|---:|---:|
| WL | TabPFN (EFD_SIZES) | 0.096710 | 0.077048 | 0.9513 | 702 |
| HL | TabPFN (HOG_LF) | 0.113075 | 0.116321 | 0.8209 | 700 |
| EL | ResNet18 (LF + head photo) | 0.050759 | 0.051733 | 0.7923 | 633 |
| TL | TabPFN (EFD_LF) | 0.317124 | 0.307339 | 0.9407 | 700 |

WL and EL retain their original evaluations. HL and TL were evaluated after a
CV-only revised selection on a previously used historical test set; these are
secondary descriptive evaluations, not independent external validation.

## Repository structure

```text
configs/       Benchmark, tuning and final model configurations
src/           Preprocessing, features, models, training and evaluation
scripts/       Training, tuning, evaluation, inference and baseline comparison
jobs/          Slurm scripts for Izar
notebooks/     Preprocessing and result analysis
scale_extraction/  Physical scale extraction resources
```

## Installation

Python 3.10 is recommended. Install [Miniconda](https://docs.anaconda.com/miniconda/) and Git, then clone the repository (access may be required):

```bash
git clone https://github.com/loicmisenta/ant-morphology-prediction.git
cd ant-morphology-prediction
conda create -n ant-morphology python=3.10 pip -y
conda activate ant-morphology
```

The environment name is the same on all platforms; only the PyTorch wheel differs. The common `requirements.txt` includes preprocessing, scale extraction, models, analysis and notebooks.

**Local Linux/Windows (CPU):**

```bash
python -m pip install -r requirements-local.txt
```

**Local Linux/Windows (NVIDIA GPU):** install the CUDA build suitable for your driver. For CUDA 12.6 use the same requirements as Izar; for CUDA 12.8 use:

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

On macOS, install `requirements.txt` directly; full tuning and final evaluation currently require CUDA. CPU installation is sufficient for preprocessing, analysis, and CPU-compatible development benchmarks. See the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) for supported builds.

**Izar (Linux, NVIDIA V100):**

```bash
python -m pip install -r requirements-izar.txt
```

All installations can be checked with:

```bash
python -m pip check
python -c "import torch, torchvision, tabpfn, cv2, pyefd, pyreadr; print(torch.__version__, torch.cuda.is_available())"
```

The dependency files pin the known core versions of the experimental stack and constrain the other direct dependencies. They are installation specifications, not a byte-for-byte lock of the original environment. Historical campaign audits require the exact package versions recorded in their manifests. TabPFN and torchvision may need network access to download pretrained weights, and TabPFN may require model-provider authentication. W&B logging is optional (`wandb login` for online logging, or `--wandb-mode disabled` for the training scripts).

## Data preparation

The photographs, segmentation masks, reference measurements and generated artifacts are not bundled with the repository. Obtain authorized access to the original data and retain the original specimen IDs and historical splits.

The unified preprocessing notebook expects the following historical inputs:

```text
data/
  mor_dig.RData                     # or Morphology/mor_dig.RData
  processed/wl/
    dataset_preprocessing.csv       # paths, scale metadata and specimen IDs
    partitions.csv                  # historical development/test and folds
```

The original photo and mask paths must be accessible on your machine. If moving the raw data, update those paths before preprocessing. The project uses pre-existing anatomical masks and scale metadata; it does not provide a new segmentation model.

Open JupyterLab locally:

```bash
python -m ipykernel install --user --name ant-morphology --display-name "Python (ant-morphology)"
jupyter lab
```

Run `notebooks/00_preprocessing.ipynb` using the `ant-morphology` kernel with `SMOKE_TEST = False`. The resulting `data/processed/unified_protocol/` contains `features.csv`, `splits.csv`, `metadata_quality.csv`, `errors.csv`, and the `masks/` and `photos/` arrays. This step is only needed once; the processed directory can be reused on another machine.

## Reproducing the experiments

The four files `configs/WL.yaml`, `HL.yaml`, `EL.yaml`, `TL.yaml` define the
entire benchmark. Use the original training, tuning, evaluation and inference
scripts. Full Git history is needed to audit the immutable historical eligibility
policy and training source hashes. Keep archived data, manifests and package
versions; results are ignored by Git.

### Training and selective tuning

```bash
# Full benchmark, or add --only EXPERIMENT to fit specific configurations.
sbatch jobs/training.sh WL
python scripts/tune.py --list --target WL
python scripts/tune.py --target WL --model SVR__LF__raw --dry-run
sbatch jobs/tuning.sh --target WL --model SVR__LF__raw
sbatch jobs/tuning.sh --target HL --model TabPFN__HOG_LF__raw TabPFN__EFD_HOG_LF__raw
```

`--model` accepts exact experiment names or model families. Optional filters
include `--features`, `--cleaning`, `--limit`, and `--smoke`. Historical
`--index` values retain their original meaning. For a fresh reproduction use a
separate checkout and results root; after training, pin the full benchmark
campaign IDs in `configs/tuning.yaml` (`reference_campaigns`). For historical
comparisons the original cohort is enforced; stop if eligibility changes.

### Auditing and selection

The published `configs/final.yaml` is the frozen CV selection after consolidation.
Run an audit in a separate output folder to avoid changing published artifacts:

```bash
python scripts/evaluate.py --audit --config configs/final.yaml --output results/audit_check
```

For a new selection use `scripts/freeze_selection.py --output PATH`, audit it,
then evaluate in a separate staging directory only. Reusing the historical
held-out set requires `--allow-reused-test`; report such scores as secondary.
Do not evaluate again simply to verify a saved model. Partial and duplicate
full tuning campaigns are rejected by the audit; smoke runs are excluded.

## Analysis and inference

The notebooks in `notebooks/analysis/` use `results/cluster/comparison.csv`
(the complete benchmark index), `results/tuning/`, `results/final/` and, when
available, matched `results/baselines/`. Execute the notebooks from a checkout
with the corresponding saved results and data. Clear outputs are intentional:
regenerate figures and interpretation from the current artifacts.

```bash
sbatch jobs/prediction.sh --verify --config configs/final.yaml --models results/final
# New unlabeled specimens, after preprocessing:
python scripts/predict.py --input /path/to/features.csv --data /path/to/processed-data --target all
```

Verification reloads models and compares predictions without refitting. Reports
are written to `results/inference/`. The immutable original benchmark campaigns
and subsequent campaign files remain in their original paths (including the
historically named `results/extension/`); their manifests and Git revisions are
provenance, not a second pipeline. Previous final results and baseline reports
are preserved under `results/archive/`. Never overwrite them.
