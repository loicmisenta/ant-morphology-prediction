# Ant Morphology Prediction

Predict four ant measurements in millimetres from calibrated profile photographs and segmentation masks. The targets are Weber's length (WL), head length (HL), eye length (EL) and total length (TL). EL uses head features and photographs because eyes have no separate mask.

We compare classical regression, tree ensembles, convolutional networks and a tabular foundation model to study how much geometry, contour shape and texture contribute to each measurement. Developed for EPFL Machine Learning (CS-433, Fall 2026) in collaboration with the University of Lausanne (UNIL).

[Quick start](#quick-start) · [Preprocessing](#preprocessing) · [Training](#training) · [Tuning](#tuning) · [Inference](#inference) · [Results](#results) · [Report figures](#report-figures) · [Notebooks](#notebooks)

## Quick start

Choose [Local CPU](#local-cpu), [Local GPU](#local-gpu), [Existing environment](#existing-environment) or [Izar](#izar).

### Before you start

**1. Open the repository.** If you downloaded a ZIP, open a terminal in the extracted folder and skip these two commands.

```bash
git clone --branch benchmark-extension https://github.com/loicmisenta/ant-morphology-prediction.git
cd ant-morphology-prediction
```

**2. Get the data.** The [UNIL dataset on Zenodo](https://doi.org/10.5281/zenodo.25185863) is restricted to authorized EPFL project evaluators. Request access on Zenodo or use the private link you received. Allow about 10 GB for installation, plus space for your results.

Copy [.env.example](.env.example) to `.env` in the project root. On a shared Linux machine, run `chmod 600 .env` before adding the complete private link. Keep it secret.

```dotenv
ZENODO_SHARE_LINK="PASTE_THE_COMPLETE_PRIVATE_URL_HERE"
```

The installer uses the exact version in your link. For `--all`, use a link to a version containing all four ZIPs. The script needs the full private link containing `?token=`. If you have account-based access, download the ZIPs manually, skip `.env` and add `--archives "/path/to/zip-folder"` to the download command.

**3. Set up TabPFN (optional).** The quick start training examples work without a TabPFN account. If you plan to use TabPFN for training, tuning or inference, sign in to [Prior Labs](https://ux.priorlabs.ai), accept the model license and get your [API key](https://ux.priorlabs.ai/account). Follow the [Bash or PowerShell instructions](#tabpfn-authentication) before your first run.

### Environment setup

Already have Python 3.10 and PyTorch? Skip to [Existing environment](#existing-environment). Otherwise, use your current Conda installation to create an environment once on the machine where you will run the project.

```bash
conda create -n ant-morphology python=3.10 pip -y
conda activate ant-morphology
```

Choose **one** installation below. On [Izar](#izar), go directly to its setup and job commands.

#### Local CPU

```bash
python -m pip install -r requirements-local.txt
```

Continue to [Local workflow](#local-workflow).

#### Local GPU

On Windows or Linux, run `nvidia-smi` to check your NVIDIA driver. Choose a compatible CUDA build from the [PyTorch 2.7.0 installation table](https://pytorch.org/get-started/previous-versions/#v270). The example uses CUDA 12.8. For CUDA 12.6 or 11.8, replace `cu128` with `cu126` or `cu118`.

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

Check that the diagnostic prints your GPU name. Avoid `requirements-local.txt` here because it selects CPU builds. Continue to [Local workflow](#local-workflow).

#### Existing environment

Replace `my-env` with your environment name. The diagnostic checks installed versions, PyTorch, torchvision and CUDA without installing anything.

```bash
conda activate my-env
python scripts/check_environment.py
```

To add missing packages and their dependencies, run the following only if needed.

```bash
python scripts/check_environment.py --install-missing
```

This option requires Python 3.10 and pip 22.2 or newer. It preserves installed versions and leaves the choice of PyTorch and torchvision builds to you. If either is absent, install a matching pair first. Version mismatches remain visible. For conflicts or exact reproduction, use a fresh environment.

### Local workflow

**Prepare data once.** To start from photographs, run both commands.

```bash
python scripts/download_data.py --mode local --raw
python scripts/preprocess.py --workers 4
```

**To skip preprocessing**, replace the download and preprocessing commands with `python scripts/download_data.py --mode local --processed`. For an external drive, add `--storage "D:/AntData"` or `--storage "/mnt/disk/AntData"` to the download command.

**CPU training example — Ridge and Random Forest.** Run this command as written to compare these two models, or replace the names after `--only` with your own selection. See [Training](#training) to choose the target, model and features.

```bash
python scripts/train.py --config configs/WL.yaml --only Ridge__LF__raw RandomForest__LF__raw --device cpu --wandb-mode disabled
```

**GPU training example.** Train ResNet18 for eye length with head photographs and geometry.

```bash
python scripts/train.py --config configs/EL.yaml --only ResNet18__LF__raw --device cuda --wandb-mode disabled
```

Open `results/cluster/<target>/full/<run>/comparison.csv` to compare mean absolute error (MAE) across five folds. To use saved models directly, skip training and go to [Inference](#inference).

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

Find the job logs in `logs/` and the scores in `results/cluster/WL/full/<run>/comparison.csv`. To [start from raw data on Izar](docs/reproduction.md#izar-from-a-clean-checkout), replace the last two commands with the following. This job rebuilds features, compares them with the processed archive, trains SVR, runs a short MaskCNN example and tries two SVR settings.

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
| `--artifacts` | Historical trials, predictions and baselines (optional) | `data/experiment_artifacts/` |
| `--all` | Raw data, processed inputs, models and available audit files | All available locations |

Without a selection flag, the downloader installs raw and processed data. Use `--raw` alone to rebuild the processed directory locally. Preprocessing refuses to overwrite an existing directory. To estimate scales directly from the photographs, see [scale extraction](docs/reproduction.md#optional-scale-extraction-and-ablation).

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

Cross-validation trains a separate model per fold. For new specimens, use the [fitted models](#inference). To fit and save a new final model after selection, follow the [final evaluation procedure](docs/reproduction.md#freeze-a-new-selection-and-evaluate-only-when-appropriate).

### Define your own experiment

Copy [compare_WL.yaml](configs/examples/compare_WL.yaml), edit the second entry’s `model`, `features`, `params` and `name`, then pass your file to `--config`. To implement a new estimator, follow [Ridge](src/models/regression/ridge.py) and register it in [MODEL_REGISTRY](src/training/registry.py).

## Tuning

Tuning reconstructs the common development cohort and folds from processed inputs and the experiment definitions in this repository. A source ZIP works without Git history or previous benchmark runs.

**Choose a target and model.** For example, tune an SVR for head length using length and shape features.

```bash
python scripts/tune.py --list --target HL
python scripts/tune.py --target HL --model SVR__LF__raw --device cpu --wandb-mode disabled --output results/examples/tuning
```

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

> **Memory warning.** Predicting all 3,506 specimens at once saturated an 8 GB laptop GPU in our tests. For full runs, use a GPU with sufficient memory locally or on Izar. On smaller machines use CPU or supply a smaller input CSV.

**Predict Weber’s length locally**

```bash
python scripts/predict.py --input data/processed/unified_protocol/features.csv --data data/processed/unified_protocol --models data/trained_models --config data/trained_models/final.yaml --target WL --device cpu
```

**Predict all four measurements on a local NVIDIA GPU** after [TabPFN authentication](#tabpfn-authentication). Use `--target EL` to run only ResNet18 without TabPFN.

```bash
python scripts/predict.py --input data/processed/unified_protocol/features.csv --target all --device cuda
```

**Predict all four measurements on Izar**

```bash
sbatch --account="$ACCOUNT" jobs/prediction.sh --input data/processed/unified_protocol/features.csv --data data/processed/unified_protocol --models data/trained_models --config data/trained_models/final.yaml --target all
```

Find `predictions.csv` and `coverage.csv` under `results/inference/<run>/`. For new specimens, provide a CSV with unique `specimen_id` values and the required numerical features. EL also needs a `head_photo_file` column pointing to the corresponding image arrays. Ground-truth lengths are optional.

## Experimental protocol

The fixed split assigns 2,804 of 3,506 specimens to development and 702 to testing. We compare experiments on common eligible specimens using five development folds and select by mean absolute error (MAE). The 796 development evaluations include 324 tuning trials.

Evaluation requires valid inputs and a positive reference measurement. HL and TL each retain 700 test specimens. EL retains 633 because 67 additional specimens have a recorded eye length of zero. Inference can still predict those rows when their inputs are available.

## Results

| Target | Selected model (features) | CV MAE (mm) | Test MAE (mm) | Test R² | Test N |
|---|---|---:|---:|---:|---:|
| WL | TabPFN (EFD_HOG_SIZES) | 0.093558 | 0.075015 | 0.9570 | 702 |
| HL | TabPFN (HOG_LF) | 0.113075 | 0.116321 | 0.8209 | 700 |
| EL | ResNet18 (LF + head photo) | 0.050759 | 0.051733 | 0.7923 | 633 |
| TL | TabPFN (EFD_LF) | 0.317124 | 0.307339 | 0.9407 | 700 |

Following an initial test evaluation, the benchmark was extended to cover missing model–feature combinations. All model selection and hyperparameter tuning decisions were based exclusively on development cross-validation, independently of test performance. The revised WL, HL and TL models were evaluated on the same historical test partition.

[All 796 development evaluations](results/summary/all_results.csv) · [Final test scores](results/final/comparison.csv) · [Selected models](configs/final.yaml) · [Reproduce the figures](docs/reproduction.md#reproduce-the-report-figures)

## Report figures

Install the raw, processed and model archives with `--all` on a fresh checkout, or add missing archives individually. [Set up TabPFN](#tabpfn-authentication). The preparation script predicts the eligible test specimens with the fitted models and fits ten simple baselines on development data. It saves new metrics separately from the published scores. Compare the regenerated MAEs with the published values in `results/report_inputs/score_comparison.csv`. Individual predictions can vary across environments. The notebook also uses tracked development results and raw photographs.

On [Izar](#izar), submit the following job and wait for completion.

```bash
sbatch --account="$ACCOUNT" jobs/report.sh
```

Locally, run `python scripts/prepare_report.py --device cpu` or use `--device cuda` on an NVIDIA GPU. Then run all cells in [07_report_figures.ipynb](notebooks/analysis/07_report_figures.ipynb). The [report guide](docs/reproduction.md#reproduce-the-report-figures) includes a terminal command and output paths. No separate report archive is required.

### Historical results

For the original predictions and the 324 tuning trials, use `python scripts/download_data.py --artifacts`. On Izar add `--mode izar`. The installer looks for `ant_experiment_artifacts.zip` in the version specified by your private link. If the ZIP is missing from a local archive directory, `--all` reports the omission and installs the other three archives. Authorized evaluators can also obtain the ZIP privately from the team and run `python scripts/download_data.py --artifacts --archives "/path/to/zip-folder"`.

See the [historical audit](docs/reproduction.md#audit-the-published-selection-no-retraining) and [prediction comparison](docs/reproduction.md#optional-comparison-with-original-predictions) for the commands and environment requirements.

## Notebooks

The Python scripts handle preprocessing, training, tuning and inference. The notebooks are optional unless you want to regenerate the report figures.

| Directory | Purpose |
|---|---|
| [Analysis](notebooks/analysis/) | Target comparisons, outliers and report figures |
| [Exploration](notebooks/exploration/) | Dataset inspection and early WL experiments |
| [Preprocessing](notebooks/preprocessing/) | Feature engineering, scale extraction and ablation studies |
| [Archive](archive/) | Earlier notebooks, extraction code and scale outputs |

Some exploratory notebooks use intermediate files from earlier experiments. Start with the scripts above for the current workflow.

## Repository structure

```text
configs/             Experiment definitions, tuning, frozen selection
src/                 Preprocessing, features, models and training
scripts/             Python entry points for the full workflow
jobs/                Slurm CPU and GPU launchers
tests/               Automated tests
notebooks/           Preprocessing, exploration and analysis
archive/             Historical experiments and scale extraction
docs/                Reproduction guide and project reference documents
extract_results/     Archived automatic scale extraction CSVs
results/summary/     Published consolidated CSVs
results/final/       Published test comparison
```

See the [detailed guide](docs/reproduction.md) for more training options, cluster commands and the full experiment protocol.

## References and acknowledgements

**EPFL team** — Loïc Misenta, Maryam Harakat and Nour Atwi. We thank Sébastien Ollier, Tongyi Liu and Cleo Bertelsmeier for the [UNIL morphology dataset](https://doi.org/10.5281/zenodo.25185863). Specimen photographs originate from [AntWeb](https://www.antweb.org/).

- Hollmann et al. (2025), [TabPFN](https://doi.org/10.1038/s41586-024-08328-6) and the [Prior Labs implementation](https://github.com/PriorLabs/TabPFN).
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Dalal and Triggs (2005), [Histograms of Oriented Gradients for Human Detection](https://doi.org/10.1109/CVPR.2005.177).
- Kuhl and Giardina (1982), [Elliptic Fourier Features of a Closed Contour](https://www.sci.utah.edu/~gerig/CS7960-S2010/handouts/Kuhl-Giardina-CGIP1982.pdf).
- Core libraries include [scikit-learn](https://scikit-learn.org/), [PyTorch](https://pytorch.org/), [torchvision](https://github.com/pytorch/vision), [OpenCV](https://opencv.org/), [scikit-image](https://scikit-image.org/), [pyefd](https://github.com/hbldh/pyefd) and [EasyOCR](https://github.com/JaidedAI/EasyOCR). See [requirements.txt](requirements.txt) for package versions.
