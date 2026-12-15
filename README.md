# Ant Morphology Prediction

Predict four ant measurements in millimetres from calibrated profile photographs and segmentation masks. The targets are Weber's length (WL), head length (HL), eye length (EL) and total length (TL). EL uses head features and photographs because eyes have no separate mask.

[Quick start](#quick-start) · [Preprocessing](#preprocessing) · [Training](#training) · [Tuning](#tuning) · [Inference](#inference) · [Results](#results)

## Quick start

Choose [Local CPU](#local-cpu) or [Izar](#izar) after setting up the environment and dataset access.

### Before you start

**1. Set up Python 3.10 with Conda.** If you downloaded the repository as a ZIP, open a terminal in the extracted folder and start at `conda create`.

```bash
git clone --branch benchmark-extension https://github.com/loicmisenta/ant-morphology-prediction.git
cd ant-morphology-prediction
conda create -n ant-morphology python=3.10 pip -y
conda activate ant-morphology
```

**2. Get the data.** The [UNIL dataset on Zenodo](https://doi.org/10.5281/zenodo.25230509) is restricted to authorized EPFL project evaluators. Request access on Zenodo or use the private link you received. Allow about 10 GB for installation, plus space for your results.

Copy [.env.example](.env.example) to `.env` in the project root. On a shared Linux machine, run `chmod 600 .env` before adding the complete private link. Keep it secret.

```dotenv
ZENODO_SHARE_LINK="PASTE_THE_COMPLETE_PRIVATE_URL_HERE"
```

If you have the original ZIP files, skip `.env` and add `--archives "/path/to/zip-folder"` to the download command.

**3. Set up TabPFN (optional).** Both quick starts work without a TabPFN account. If you plan to use TabPFN for training, tuning or inference, sign in to [Prior Labs](https://ux.priorlabs.ai), accept the model license and get your [API key](https://ux.priorlabs.ai/account). Follow the [Bash or PowerShell instructions](#tabpfn-authentication) before your first run.

### Local CPU

Prepare the data once, then choose one or more models to predict Weber’s length (WL).

```bash
python -m pip install -r requirements-local.txt
python scripts/download_data.py --mode local --raw
python scripts/preprocess.py --workers 4
```

**To skip preprocessing**, replace the download and preprocessing commands with `python scripts/download_data.py --mode local --processed`. For an external drive, add `--storage "D:/AntData"` or `--storage "/mnt/disk/AntData"` to the download command.

**Example training run — Ridge and Random Forest.** Run this command as written to compare these two models, or replace the names after `--only` with your own selection. See [Training](#training) to choose the target, model and features.

```bash
python scripts/train.py --config configs/WL.yaml --only Ridge__LF__raw RandomForest__LF__raw --device cpu --wandb-mode disabled
```

Open `results/cluster/WL/full/<run>/comparison.csv` to compare mean absolute error (MAE) across five folds.

### Izar

In your [Izar](https://scitas-doc.epfl.ch/supercomputers/izar/) login shell, activate the environment above and substitute your Slurm account. The downloader stores the processed data on scratch and links it to `data/`. The job trains MaskCNN on a GPU.

```bash
umask 077
python -m pip install -r requirements-izar.txt
mkdir -p logs
export ACCOUNT=your-authorized-slurm-account
export ANT_CONDA_ENV="$CONDA_PREFIX"
export CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
export WANDB_MODE=disabled
python scripts/download_data.py --mode izar --processed
sbatch --account="$ACCOUNT" jobs/training.sh WL --only MaskCNN__LF__raw
```

Find the job logs in `logs/` and the scores in `results/cluster/WL/full/<run>/comparison.csv`. To [start from raw data on Izar](docs/reproduction.md#izar-from-a-clean-checkout), replace the last two commands with the following.

```bash
python scripts/download_data.py --mode izar --all
sbatch --account="$ACCOUNT" jobs/reproduce_izar.sh
```

## Preprocessing

`scripts/preprocess.py` pairs each photograph with its mask and measurements, converts pixels to millimetres and extracts geometry, shape and texture features. It also prepares image arrays for neural networks. The default calibration comes from [extract_results/](extract_results/).

| Download option | Contents | Installed location |
|---|---|---|
| `--raw` | Photos, masks, annotations and measurements | `data/Morphology/` |
| `--processed` | `features.csv`, splits, metadata and image arrays | `data/processed/unified_protocol/` |
| `--models` | Fitted models and inference configuration | `data/trained_models/` |
| `--all` | Raw data, processed inputs and fitted models | All three locations |

To estimate scales directly from the photographs, see [scale extraction](docs/reproduction.md#optional-scale-extraction-and-ablation).

## Training

Choose **what to predict** with `--config` and **which model and features to use** with `--only`.

### 1. Choose a target

| Target | Measurement | Configuration |
|---|---|---|
| WL | Weber’s length | [configs/WL.yaml](configs/WL.yaml) |
| HL | Head length | [configs/HL.yaml](configs/HL.yaml) |
| EL | Eye length | [configs/EL.yaml](configs/EL.yaml) |
| TL | Total length | [configs/TL.yaml](configs/TL.yaml) |

### 2. Choose a model and feature set

Read `SVR__HOG_LF__raw` from left to right as `model__features__cleaning`.

| Part | Example | Other options |
|---|---|---|
| Model | `SVR` — support vector regression | `Ridge`, `ExtraTrees`, `MaskCNN`, `ResNet18`, `TabPFN` |
| Features | `HOG_LF` — image gradients, lengths and shape | `SIZES` for major and minor axes, `L` for lengths, `LF` for lengths and shape, `EFD_LF` for contours plus geometry |
| Cleaning | `raw` — no outlier cleaning | `clean` for selected WL experiments |

Available combinations depend on the target and model. List the exact names for a target, then narrow the list by model. These commands list head length experiments and then show only SVR options.

```bash
python scripts/benchmark_catalogue.py --target HL
python scripts/benchmark_catalogue.py --target HL --model SVR --names
```

For WL, the catalogue lists all 314 experiments in [WL_full.yaml](configs/WL_full.yaml). Use [WL.yaml](configs/WL.yaml) for the smaller set or request 40 GB of host memory when using the full file.

### 3. Train one model or compare several

**One model.** Predict head length with SVR using length and shape features.

```bash
python scripts/train.py --config configs/HL.yaml --only SVR__LF__raw --device cpu --wandb-mode disabled
```

**Compare models or features.** Pass several names after `--only` to use the same five folds. The first two experiments compare SVR with Ridge on identical inputs. The third adds image gradients to SVR.

```bash
python scripts/train.py --config configs/HL.yaml --only SVR__LF__raw Ridge__LF__raw SVR__HOG_LF__raw --device cpu --wandb-mode disabled
```

**GPU example on Izar.** Predict eye length with ResNet18 using head photographs and geometry. Run this from the [configured Izar shell](#izar).

```bash
sbatch --account="$ACCOUNT" jobs/training.sh EL --only ResNet18__LF__raw
```

Open `results/cluster/<target>/full/<run>/comparison.csv`. Compare `MAE_mean` for average error in millimetres and `MAE_std` for variation across folds. Lower mean error is better.

### Define your own experiment

Copy [compare_WL.yaml](configs/examples/compare_WL.yaml), edit the second entry’s `model`, `features`, `params` and `name`, then pass your file to `--config`. To implement a new estimator, follow [Ridge](src/models/regression/ridge.py) and register it in [MODEL_REGISTRY](src/training/registry.py).

## Tuning

List the available searches, then run search 2 to compare 12 SVR configurations for Weber’s length on CPU. Select the lowest mean error across the five development folds.

```bash
python scripts/tune.py --list
python scripts/tune.py --index 2 --device cpu --wandb-mode disabled --output results/examples/tuning
```

For TabPFN on Izar, [set your API key](#tabpfn-authentication) and run the following in your configured shell.

```bash
sbatch --account="$ACCOUNT" jobs/tuning.sh --index 0 --output results/examples/tuning
```

### TabPFN authentication

Set your Prior Labs API key in the shell before starting Python or submitting a job. The first run downloads the pretrained weights.

**Bash**

```bash
read -rsp "Prior Labs API key: " TABPFN_TOKEN
echo
export TABPFN_TOKEN
```

**PowerShell**

```powershell
$env:TABPFN_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'Prior Labs API key' -AsSecureString)).Password
```

After execution or job submission, run `unset TABPFN_TOKEN` in Bash or `Remove-Item Env:TABPFN_TOKEN` in PowerShell.

## Inference

You need [processed inputs](#preprocessing) and fitted models. Download `ant_trained_models.zip` with the same private link. On Izar, replace `--mode local` with `--mode izar`. If you used `--all`, the models are already installed. For WL, HL and TL, [set your TabPFN API key](#tabpfn-authentication) first.

```bash
python scripts/download_data.py --mode local --models
```

**Predict Weber’s length locally**

```bash
python scripts/predict.py --input data/processed/unified_protocol/features.csv --data data/processed/unified_protocol --models data/trained_models --config data/trained_models/final.yaml --target WL --device cpu
```

**Predict all four measurements on Izar**

```bash
sbatch --account="$ACCOUNT" jobs/prediction.sh --input data/processed/unified_protocol/features.csv --data data/processed/unified_protocol --models data/trained_models --config data/trained_models/final.yaml --target all
```

Find `predictions.csv` and `coverage.csv` under `results/inference/<run>/`. For new specimens, provide a CSV with unique `specimen_id` values and the required numerical features. EL also needs a `head_photo_file` column pointing to the corresponding image arrays. Ground-truth lengths are optional.

## Results

| Target | Selected model (features) | CV MAE (mm) | Test MAE (mm) | Test R² | Test N |
|---|---|---:|---:|---:|---:|
| WL | TabPFN (EFD_HOG_SIZES) | 0.093558 | 0.075015 | 0.9570 | 702 |
| HL | TabPFN (HOG_LF) | 0.113075 | 0.116321 | 0.8209 | 700 |
| EL | ResNet18 (LF + head photo) | 0.050759 | 0.051733 | 0.7923 | 633 |
| TL | TabPFN (EFD_LF) | 0.317124 | 0.307339 | 0.9407 | 700 |

The test set was reused for WL, HL and TL after model selection on development data. These scores describe performance on this dataset.

[All 796 development evaluations](results/summary/all_results.csv) · [Final test scores](results/final/comparison.csv) · [Selected models](configs/final.yaml) · [Reproduce the figures](docs/reproduction.md#reproduce-the-report-figures)

## Repository structure

```text
configs/             Experiment definitions, tuning, frozen selection
src/                 Preprocessing, features, models and training
scripts/             Python entry points for the full workflow
jobs/                Slurm CPU and GPU launchers
notebooks/           Preprocessing, exploration and analysis
extract_results/     Archived automatic scale extraction CSVs
results/summary/     Published consolidated CSVs
```

See the [detailed guide](docs/reproduction.md) for more training options, cluster commands and the full experiment protocol.
