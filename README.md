# Ant morphology prediction

This machine learning project aims to automate the measurement of ant morphology from photographs and anatomical segmentation masks. Instead of manually measuring each specimen, we extract geometric and shape descriptors from the segmented body parts and train regression models to predict four anatomical lengths in millimetres: Weber's length (WL), head length (HL), eye length (EL) and total length (TL).

The pipeline combines physical scale calibration, image preprocessing, handcrafted features and machine learning. It compares geometric baselines, classical regressors, tree ensembles, neural networks and the tabular foundation model TabPFN. For eye length, we also use a ResNet18 model combining head photographs with numerical features.

## Results

We use 3,506 specimens, split into 2,804 development specimens and 702 held-out test specimens. Models are selected using five-fold cross-validation; the final configurations are evaluated on the eligible specimens of the reserved test set.

| Target | Best model | Test MAE (mm) | Median relative error | Test R² | Test N |
|---|---|---:|---:|---:|---:|
| WL | TabPFN (EFD_SIZES) | 0.0770 | 2.63% | 0.951 | 702 |
| HL | TabPFN (EFD_LF) | 0.1223 | 5.83% | 0.756 | 700 |
| EL | ResNet18 (LF + head photo) | 0.0517 | 16.07% | 0.792 | 633 |
| TL | TabPFN (TL_LF) | 0.3127 | 3.00% | 0.931 | 700 |

Compared with the best observed baseline on the same test specimens, the selected models reduce MAE by 33.3% (WL), 49.1% (HL), 63.6% (EL) and 64.4% (TL). For EL, the only baseline is a constant median predictor because there is no dedicated eye segmentation. Scale calibration and segmentation quality remain important limitations, particularly for eye length. These are empirical results on the historical split, not external validation.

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

Choose one of the two workflows below. Run from the repository root at a committed revision. For a fresh reproduction, use a separate checkout with empty `results/` directories; do not overwrite the original campaign. Keep the same code, data, split and environment throughout the run.

### Option A — Local machine

A CUDA-capable NVIDIA GPU is needed for the complete tuning and final evaluation workflow. First check that `torch.cuda.is_available()` returns `True`. Run the initial benchmarks:

```bash
python scripts/train.py --config configs/WL.yaml --device cuda --wandb-mode disabled
python scripts/train.py --config configs/HL.yaml --device cuda --wandb-mode disabled
python scripts/train.py --config configs/EL.yaml --device cuda --wandb-mode disabled
python scripts/train.py --config configs/TL.yaml --device cuda --wandb-mode disabled
```

For a quick CPU smoke test instead, use `python scripts/train.py --config configs/WL.yaml --device cpu --only Median__MAJOR_AXIS__raw --smoke --wandb-mode disabled` (this does not reproduce the complete experiments).

Run all 19 tuning groups (207 trials). On Bash:

```bash
for i in $(seq 0 18); do
    python scripts/tune.py --index "$i" --wandb-mode disabled || exit 1
done
```

On Windows PowerShell:

```powershell
0..18 | ForEach-Object {
    python scripts/tune.py --index $_ --wandb-mode disabled
    if ($LASTEXITCODE -ne 0) { throw "Tuning failed for index $_" }
}
```

Once all trials are complete, freeze the development-only selection, audit it and perform the final evaluation:

```bash
python scripts/freeze_selection.py
python scripts/evaluate.py --config results/reproducibility/final.yaml --audit
python scripts/evaluate.py --config results/reproducibility/final.yaml --run --wandb-mode disabled
python scripts/compare_baselines.py
```

Only proceed to each command when the previous one succeeds. The new selection configuration is saved under `results/reproducibility/`; the historical `configs/final.yaml` remains unchanged. Final results may vary with the environment and hardware.

### Option B — EPFL Izar cluster

[Izar](https://scitas-doc.epfl.ch/supercomputers/izar/) is an EPFL SCITAS GPU computing cluster used for the original experiments. Slurm allocates GPUs and schedules jobs, so training can run independently of the SSH session. Access to an appropriate project/account is required; adapt the job directives to the available allocation. The historical setup uses `gpu`, `cs-503` and V100 GPUs with the CUDA 12.6 PyTorch build. Consult [SCITAS documentation](https://scitas-doc.epfl.ch/) for current access and storage policies.

Connect and clone the same committed code revision as your local project:

```bash
ssh <username>@izar.hpc.epfl.ch
git clone https://github.com/loicmisenta/ant-morphology-prediction.git
cd ant-morphology-prediction
```

Create the `ant-morphology` Conda environment and install `requirements-izar.txt` as described above. Transfer the preprocessed `unified_protocol/` directory to `data/processed/` in the cluster checkout, preferably using scratch storage for large arrays. For example, from a local terminal (replace `<username>` and prepare the remote destination first):

```bash
scp -r data/processed/unified_protocol <username>@izar.hpc.epfl.ch:~/ant-morphology-prediction/data/processed/
```

The saved mask/photo paths are rebased to the processed-data directory by the training and evaluation scripts. Keep a backup outside scratch storage.

The Slurm scripts activate `ant-morphology` by default. `ANT_CONDA_ENV` and `CONDA_SH` can override the environment name and Conda initialization path. Set `WANDB_MODE=disabled` if logging is not needed.

```bash
mkdir -p logs
export WANDB_MODE=disabled
for target in WL HL EL TL; do
    sbatch jobs/training.sh "$target"
done
squeue -u "$USER"
```

Wait for all four benchmark jobs to finish successfully, then submit tuning:

```bash
sbatch --array=0-18%3 jobs/tuning.sh
squeue -u "$USER"
```

Inspect the `logs/` files and use `sacct` to check job exit states. After all 19 array tasks have completed successfully, run the development audit on the login node:

```bash
conda activate ant-morphology
# Match the four-CPU job allocation used during tuning.
export SLURM_CPUS_PER_TASK=4
python scripts/freeze_selection.py
python scripts/evaluate.py --config results/reproducibility/final.yaml --audit
unset SLURM_CPUS_PER_TASK
```

Submit the GPU evaluation only if both commands succeed:

```bash
sbatch jobs/evaluation.sh --config results/reproducibility/final.yaml
```

Once final evaluation succeeds, run the supplementary CPU analysis:

```bash
python scripts/compare_baselines.py
```

### Original experiment vs. fresh reproduction

`configs/final.yaml` contains the exact winners and campaign IDs from the original experiment. To verify that campaign, restore the archived `results/cluster/`, `results/tuning/`, data and exact manifest package versions, then run `python scripts/evaluate.py --audit` in a separate reproduction copy. A newly generated campaign has different IDs and must use `freeze_selection.py` instead. Never use the historical test results to change the model choices. The audit checks hashes, folds, complete trial counts and effective parameters, and final evaluation refuses to overwrite existing final target directories. For historical audits, the source files must match the recorded hashes (including line endings); keep the archived original artifacts.

## Analysis and inference

The `notebooks/analysis/` notebooks (01–06) load saved results and create comparison plots, learning curves, test error analysis and outlier galleries. Copy `results/cluster/`, `results/tuning/`, `results/final/` and `results/baselines/` from Izar to your local checkout before running them. Full outlier inspection also requires the original photographs and masks. No GPU or retraining is required for these notebooks.

Reload and verify the saved models:

```bash
python scripts/predict.py --verify --device cuda
# On Izar: sbatch jobs/prediction.sh --verify
```

Predict the four lengths for a real new, already preprocessed dataset:

```bash
python scripts/predict.py --input /path/to/features.csv --data /path/to/processed-data --target all
```

Replace the example paths with an actual dataset. Reference lengths are not required. Predictions and coverage reports are saved under `results/inference/`.

All generated results (CV predictions, tuning manifests, fitted models, metrics and figures) are stored in `results/` and ignored by Git. Archive these files, the exact data and the environment separately; they are needed to reproduce the reported numbers. To record the resolved environment after installation, use `python -m pip freeze` and save the output alongside the experiment manifests.
