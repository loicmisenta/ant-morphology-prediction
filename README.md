# Ant Morphology Prediction

Predict ant anatomical lengths from photographs and anatomical segmentation masks using geometric features, shape descriptors and machine learning. The pipeline predicts Weber's length (WL), head length (HL), eye length (EL) and total length (TL), all in millimetres. Eye length uses head-derived features and photographs because the eyes are not segmented separately.

**Workflow:** Preprocessing → Training → Hyperparameter tuning → Model selection and evaluation → Inference.

## Installation

Python 3.10 is recommended. Clone the repository with its full Git history (required for historical audits):

```bash
git clone -b benchmark-extension https://github.com/loicmisenta/ant-morphology-prediction.git
cd ant-morphology-prediction
conda create -n ant-morphology python=3.10 pip -y
conda activate ant-morphology
```

| Environment | Installation |
|---|---|
| Local Linux/Windows CPU or Jed | `python -m pip install -r requirements-local.txt` |
| Izar (NVIDIA V100, CUDA 12.6) | `python -m pip install -r requirements-izar.txt` |

For other NVIDIA GPUs, select a compatible [PyTorch build](https://pytorch.org/get-started/previous-versions/) and install `requirements.txt`. On macOS, install `requirements.txt` directly; the published final evaluation requires CUDA. The dependency files describe supported installations, not an exact lock of the historical environment. An exact historical audit requires the package versions recorded in the campaign manifests, including the PyTorch build; a CPU-only installation on Jed is not automatically identical to the archived CUDA environment.

```bash
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

TabPFN and torchvision may require pretrained-weight downloads and authentication. W&B logging is optional: use `wandb login`, `--wandb-mode offline`, or `--wandb-mode disabled` for training, tuning and final evaluation.

## Quick start

Run the commands from the repository root. The original data and saved model artifacts require authorized access and are not included in Git. See the following sections for details.

### Preprocessing

```bash
python scripts/preprocess.py --smoke --workers 4 --output data/processed/smoke_cli
python scripts/preprocess.py --workers 8
```

Both commands reconstruct the historical eligibility and splits from the source data. The first extracts unified features for a small development-only sample; the second extracts them for the entire cohort into `data/processed/unified_protocol/` if that directory does not already exist. Eligibility must be checked over the full source dataset even in smoke mode. Preprocessing is CPU-parallel; no GPU is required.

### Training

```bash
python scripts/train.py --config configs/WL.yaml --only SVR__LF__raw --device cpu --wandb-mode disabled
```

Choose another target, experiment or YAML to change the model. Training performs development cross-validation, not final test evaluation or deployment export.

### Inference

With the trusted fitted model bundle and compatible preprocessed features available:

```bash
python scripts/predict.py --input /path/to/features.csv --data /path/to/processed-data --models results/final --target all --device cuda
```

Use `--target WL`, `HL`, `EL` or `TL` for a single measurement. No retraining is performed.

## 1. Data preparation

The original labeled dataset comprises photographs, pre-existing anatomical masks, reference measurements and manual scale annotations. Obtain authorized access to these files. The pipeline does not generate anatomical segmentation masks. Automatic scale extraction results are provided in the repository (`extract_results/scale_results_*.csv`); reuse these archived values for the published preprocessing protocol.

```text
ant-morphology-prediction/
  extract_results/
    scale_results_*.csv         # existing automatic calibration outputs
  data/                         # or data/Morphology/
    mor_dig.RData
    WL_digitalized.txt
    images/
      original/                 # profile JPG photographs
      mask/                     # PNG anatomical class labels
      vizualize/                # optional, not used for training
```

No pre-generated `dataset_preprocessing.csv` or `partitions.csv` is required. The CLI first associates specimens with profile images (`_p_1`), joins the automatic and manual scales, checks historical WL eligibility, and reconstructs the 80/20 split and five development folds from sorted specimen IDs using seed 42. It then extracts the unified features and visual arrays for WL, HL, EL and TL. The automatic scale (not the manual comparison) is used for physical calibration. The old notebooks are retained for provenance; temporary legacy cropped PNG files are not written.

```bash
python scripts/preprocess.py --workers 8
```

For data stored elsewhere, use `--data-root PATH` (or `--rdata`, `--images`, `--annotations`, `--scales` to override individual inputs). To check only the reconstructed cohort and folds without computing the unified descriptors:

```bash
python scripts/preprocess.py --prepare-only --workers 8 --output data/processed/metadata_check
```

This saves newly generated intermediate metadata and partitions in the requested directory. The expected cohort is 3,506 specimens (2,804 development and 702 test). If archived `data/processed/wl/partitions.csv` or `data/processed/unified_protocol/splits.csv` exists, every ID, split and fold is compared to it automatically. Use `--reference-splits PATH` for an archived file elsewhere (repeatable). Mismatches abort preprocessing; counts alone do not establish exact split identity. For compatibility with previously generated intermediate files, use `--legacy-dir PATH` explicitly; `--path-root` and `--path-map OLD NEW` apply to that mode.

Full output:

```text
data/processed/unified_protocol/
  features.csv
  splits.csv
  metadata_quality.csv
  errors.csv
  masks/
  photos/
```

The CLI ports eligibility from `notebooks/preprocessing_wl.ipynb` and retains the parameters and feature functions of `notebooks/00_preprocessing.ipynb`. The metadata reconstruction has been tested on synthetic input, but full numerical equivalence to the archived dataset must be checked on the original images before substituting regenerated data. A smoke dataset is **not** a training dataset. Existing output directories are never overwritten. For the published audit, reuse the original processed files without rewriting them: even regenerated paths can change CSV hashes.

## 2. Training

### Experiment configurations

| File | Purpose |
|---|---|
| `configs/WL.yaml` | Historical WL catalogue and registered tuning candidates |
| `configs/HL.yaml`, `EL.yaml`, `TL.yaml` | Head, eye and total length benchmarks |
| `configs/wl_grid/` | Archived extended WL benchmark definitions |
| `configs/WL_full.yaml` | Generated, complete WL training catalogue (314 unique configurations) |
| `configs/tuning.yaml` | Search spaces, budgets and reference campaign IDs |
| `configs/final.yaml` | Frozen published selection and campaign pins |

Generate the complete WL training catalogue and list available experiments:

```bash
python scripts/benchmark_catalogue.py --write-wl
python scripts/benchmark_catalogue.py --target WL
python scripts/benchmark_catalogue.py --target WL --model TabPFN
```

The generator deduplicates identical entries, rejects conflicting definitions and checks the experiment names against the published benchmark CSV. It does not change the historical YAMLs. `WL_full.yaml` is a training configuration, not an audit reference or a replacement for `WL.yaml`.

Example experiment definition:

```yaml
target: WL
wandb_project: ant-morphology-prediction
experiments:
  - name: SVR__LF__raw
    model: SVR
    features: LF
    cleaning: raw
    params:
      C: 100.0
      gamma: 0.01
      epsilon: 0.01
```

Available families include linear and regularized regression, SVR, KernelRidge, KNN, tree ensembles, MLP, MaskCNN, ResNet18 and TabPFN, alongside geometric and median baselines. The registry supports selected log-log and frozen-backbone variants. Use the exact experiment name to distinguish variants.

| Feature family | Examples |
|---|---|
| Geometry | `SIZES` (major/minor axes), `L` (lengths), `LF` (lengths and shape), `PROJECTED` |
| Shape descriptors | `EFD`, `HOG`, `EFD_HOG` |
| Combined | `EFD_SIZES`, `HOG_LF`, `EFD_HOG_SIZES`, `EFD_HOG_LF` |
| Head-photo HOG | `PHOTO_HOG`, `PHOTO_HOG_LF` where supported |

Feature definitions and target-specific availability are in `src/features/feature_sets.py` and the experiment YAMLs. Not every model supports every feature set.

### Run a configuration

```bash
python scripts/train.py --config configs/WL_full.yaml --only TabPFN__EFD_HOG_SIZES__raw --device cuda
```

Omit `--only` to run all configurations in a YAML, or pass several exact experiment names after it. `--only` preserves the common cohort determined by the full YAML. A custom YAML can change eligibility; use the historical YAML and `--expected-cohort` when exact cohort comparison is required. The current training implementation requires the historical 2,804 development rows and five folds, and is not a general arbitrary-dataset training API.

Use `--smoke` with a complete preprocessed dataset for a small five-fold training check. `--data PATH` locates processed inputs; `--output PATH` selects a separate results root. The benchmark produces manifests, common development IDs, per-fold scores, out-of-fold predictions, comparison CSVs and completion markers. It does not inspect held-out test performance.

### Hyperparameter tuning

```bash
python scripts/tune.py --list --target WL
python scripts/tune.py --target WL --model TabPFN__EFD_HOG_SIZES__raw --dry-run
python scripts/tune.py --target WL --model TabPFN__EFD_HOG_SIZES__raw --device cuda
```

`--model` accepts exact experiment names or registered model families. Optional filters: `--features`, `--cleaning`, `--limit`, `--smoke`. The search uses the registered experiment definitions and `configs/tuning.yaml`; explicit searches require complete reference benchmark artifacts with matching data hashes. `--limit` and `--smoke` are useful for development but do not constitute full auditable tuning campaigns.

The tuning catalogue remains the historical per-target YAML (not the generated `WL_full.yaml`). Registering an additional WL configuration for tuning requires careful preservation of the original experiment prefix and compatible reference manifests. Do not modify the published audit inputs merely to explore another configuration.

## 3. Running on EPFL SCITAS

| Cluster | Partition | Workload |
|---|---|---|
| [Jed](https://scitas-doc.epfl.ch/supercomputers/jed/) | `academic` for students; other authorized partitions for research | CPU preprocessing and classical regressors |
| [Izar](https://scitas-doc.epfl.ch/supercomputers/izar/) | `gpu` | TabPFN, neural networks and final evaluation/inference |

Connect to `USERNAME@jed.hpc.epfl.ch` or `USERNAME@izar.hpc.epfl.ch`. From the repository root on the selected cluster:

```bash
mkdir -p logs
export ACCOUNT=your-authorized-slurm-account
export DATA=/path/to/unified_protocol
```

Use the actual Slurm account assigned to you; no account is hard-coded in the job scripts. The jobs activate the `ant-morphology` Conda environment by default. Override `ANT_CONDA_ENV` or `CONDA_SH` if needed. `/scratch` is cluster-specific, so a dataset on Izar scratch must be copied to Jed or made accessible through authorized shared storage. See [SCITAS storage documentation](https://scitas-doc.epfl.ch/storage/file-system/). Keep durable copies of data, models and results outside temporary scratch.

### Preprocessing — Jed

```bash
sbatch --account="$ACCOUNT" jobs/preprocess.sh --smoke --output data/processed/smoke_jed
sbatch --account="$ACCOUNT" --cpus-per-task=8 jobs/preprocess.sh --data-root /path/to/raw-data --output "$DATA"
```

The number of workers defaults to the allocated CPU count. The full output directory must not exist yet. Provide path mappings if the raw image paths have changed.

### Training — Jed (CPU)

```bash
sbatch --account="$ACCOUNT" jobs/training_cpu.sh configs/WL.yaml --only SVR__LF__raw --data "$DATA"
```

### Training — Izar (GPU)

```bash
sbatch --account="$ACCOUNT" jobs/training.sh configs/WL_full.yaml --only TabPFN__EFD_HOG_SIZES__raw --data "$DATA"
```

The scripts also accept the legacy target shorthand, e.g. `jobs/training.sh HL`. Select a different configuration with the first argument and choose experiments using `--only`. The complete WL catalogue should be generated first. For an entire published target benchmark, select CPU and GPU experiments separately from the same catalogue so that both groups retain its common cohort. For example, on Jed:

```bash
python scripts/benchmark_catalogue.py --write-wl
mapfile -t EXPERIMENTS < <(python scripts/benchmark_catalogue.py --target WL --device cpu --names)
test "${#EXPERIMENTS[@]}" -gt 0 && sbatch --account="$ACCOUNT" jobs/training_cpu.sh configs/WL_full.yaml --only "${EXPERIMENTS[@]}" --data "$DATA" --output results/reproduction/benchmark
```

On Izar, use `--device cuda` in the catalogue command and `jobs/training.sh`. For HL, EL or TL use the respective target YAML. Resource requests can be overridden with `sbatch` options such as `--time`; a whole benchmark may require splitting into smaller jobs. Do not assume wall-clock durations are comparable between clusters.

### Tuning

```bash
# Jed
sbatch --account="$ACCOUNT" jobs/tuning_cpu.sh --target WL --model SVR__PROJECTED__raw --data "$DATA"
# Izar
sbatch --account="$ACCOUNT" jobs/tuning.sh --target WL --model TabPFN__EFD_HOG_SIZES__raw --data "$DATA"
```

For an isolated reproduction add `--output` and `--reference-root`. The historical index-based tuning interface and array semantics are retained.

### Inference — Izar

```bash
sbatch --account="$ACCOUNT" jobs/prediction.sh --input /path/to/features.csv --data /path/to/processed-data --models results/final --target all
```

Monitor jobs with `squeue -u "$USER"`; logs are written to `logs/`. The historical WL extension array scripts remain available. They accept `ANT_DATA` and `ANT_REFERENCE` environment overrides (the reference is the complete archived campaign directory); data and cohort hashes are checked before fitting. They require the correct array bounds from `configs/wl_grid/*.txt` and the corresponding CPU or GPU partition/resource options.

## 4. Published results

The dataset contains 3,506 specimens (2,804 development and 702 historical test). Target-specific eligibility reduces some cohorts. Model selection uses mean five-fold development MAE only.

| Target | Benchmark configurations | Tuning trials |
|---|---:|---:|
| WL | 314 | 126 |
| HL | 52 | 72 |
| EL | 55 | 63 |
| TL | 51 | 63 |
| **Total** | **472** | **324** |

The 796 records include baseline, benchmark and tuning evaluations; tuning trial zero is the untuned reference. They are not 796 distinct model-feature combinations.

| Target | Selected model (features) | CV MAE (mm) | Test MAE (mm) | Test R² | Test N |
|---|---|---:|---:|---:|---:|
| WL | TabPFN (EFD_HOG_SIZES) | 0.093558 | 0.075015 | 0.9570 | 702 |
| HL | TabPFN (HOG_LF) | 0.113075 | 0.116321 | 0.8209 | 700 |
| EL | ResNet18 (LF + head photo) | 0.050759 | 0.051733 | 0.7923 | 633 |
| TL | TabPFN (EFD_LF) | 0.317124 | 0.307339 | 0.9407 | 700 |

The EL evaluation is retained from the original selection. WL, HL and TL were re-evaluated after development-only revised selection on the previously used historical test set. These test scores are secondary descriptive evaluations, not independent external validation.

Summary CSVs are available in `results/summary/`; the frozen model configuration is `configs/final.yaml` and the final performance table is `results/final/comparison.csv`.

## 5. Reproducibility and evaluation

### Audit the published selection (no retraining)

The original data, complete archived benchmark references, all 324 tuning trials and their manifests, predictions and fold-level scores are necessary. Obtain these artifacts separately; summary CSVs are insufficient. Preserve the full Git history and the exact package versions recorded in each manifest. Restore the pinned benchmark directories under `results/cluster/` and the 31 pinned tuning campaign directories under one common root, for example `results/tuning_combined/` (original directories or symlinks to them). The campaign names and manifest hashes are recorded in `configs/final.yaml` and `configs/tuning.yaml`.

```bash
python scripts/evaluate.py --audit --config configs/final.yaml --tuning-root results/tuning_combined --output results/audit_check
```

The audit checks the data hashes, source revisions, package versions, hyperparameters, cohorts, five-fold assignments, metrics and out-of-fold predictions. It does not train or evaluate on the test set.

### Reproduce development experiments from scratch

Use a separate checkout and results root. Run the published benchmark definitions from Section 2/3. For tuning reference campaigns, train the complete corresponding active or historical target YAML in a single full campaign; a `--only` run, split CPU/GPU campaign or generated `WL_full.yaml` is not a complete reference accepted by the current tuning code. Pin the resulting reference IDs in `configs/tuning.yaml` in the separate reproduction checkout, without changing the historical experiment prefix, search spaces or seeds. Preserve data and cohort checks. Do not point published audit pins at new campaign IDs.

The original index plan comprises 207 trials. List its indices with `python scripts/tune.py --list`; submit each historical index via `--index` (or the matching Slurm array), choosing CPU/GPU resources appropriate to the corresponding model. The 117 additional trials are the following explicit selections; the reference trial is included in each search budget.

| Target | Additional exact experiment names |
|---|---|
| WL | `SVR__LF__raw`, `TabPFN__EFD_HOG_SIZES__raw`, `TabPFN__HOG_SIZES__raw`, `TabPFN__EFD_L__raw`, `TabPFN__HOG_L__raw`, `SVR__PROJECTED__raw`, `ExtraTrees__EFD_LF__raw` |
| HL | `TabPFN__HOG_LF__raw`, `TabPFN__EFD_HOG_LF__raw` |
| EL | `TabPFN__HOG_LF__raw`, `TabPFN__EFD_HOG_LF__raw` |
| TL | `TabPFN__EFD_LF__raw` |

Run these with `scripts/tune.py --target TARGET --model EXPERIMENT`, forwarding the same data, reference and output roots. Do not rerun the same base experiment twice into the selection root; partial/duplicate full campaigns are rejected. If a different environment or regenerated dataset is used, do not claim byte-identical reproduction of the archived campaigns.

### Freeze a new selection and evaluate only when appropriate

For a complete new tuning archive in an isolated reproduction checkout, run:

```bash
python scripts/freeze_selection.py --tuning-root results/reproduction/tuning --reference-root results/reproduction/reference --expected-trials 324 --output results/reproduction/final.yaml
python scripts/evaluate.py --audit --config results/reproduction/final.yaml --tuning-root results/reproduction/tuning --reference-root results/reproduction/reference --output results/reproduction/evaluation
```

Review the audited development-only selection. Final evaluation requires a GPU, compatible source revision and an unchanged audit snapshot. The original test set has already been evaluated; only run a new secondary evaluation if explicitly justified, in a separate output directory:

```bash
sbatch --account="$ACCOUNT" jobs/evaluation.sh --config results/reproduction/final.yaml --tuning-root results/reproduction/tuning --reference-root results/reproduction/reference --output results/reproduction/evaluation --allow-reused-test
```

Forward the same `--data` path to every command when using a non-default dataset location. For an individual target use `--target WL` (the audit still checks all trials). Never use test scores to choose models or hyperparameters. Do not re-evaluate the historical test set just to check a saved model.

## 6. Inference and analysis

A fitted model bundle includes the target subdirectories, model artifacts, their `config.json`, `model_status.json`, `complete.json` and matching frozen YAML. Load trusted serialized objects only. The current predictor supports the published TabPFN and ResNet18 models; it does not automatically deploy arbitrary CV experiments.

Prediction requires a feature CSV with unique `specimen_id` values and the exact required numerical columns. EL also requires compatible `head_photo_file` arrays. Ground-truth lengths are not needed. The historical preprocessing CLI reconstructs the labeled study dataset; it is not a general raw-image inference tool. For new specimens, prepare equivalent calibrated features and visual inputs before prediction. Results are saved in timestamped directories under `results/inference/` (`predictions.csv`, `coverage.csv`).

Verify the fitted models against archived predictions without retraining:

```bash
sbatch --account="$ACCOUNT" jobs/prediction.sh --verify --config configs/final.yaml --models results/final --data "$DATA"
```

Run matched geometric/median baseline analysis with the complete final artifacts:

```bash
python scripts/compare_baselines.py --final results/final --output results/baselines_reproduction
```

This does not refit the selected ML models. For the published report, the current baseline outputs are under `results/baselines_final/` on the experiment storage. Analysis notebooks use `results/summary/`, the final comparison CSV and, for prediction-level figures, the archived test predictions and matched baseline outputs. Copy those artifacts to the analysis machine using an authorized transfer; they are not all tracked in Git.

## Repository structure

```text
configs/             Experiment definitions, tuning, frozen selection
  wl_grid/           Historical WL extension configurations
src/                 Preprocessing, features, models and training
scripts/             Python entry points for the full workflow
jobs/                Slurm CPU and GPU launchers
notebooks/           Preprocessing, exploration and analysis
extract_results/    Archived automatic scale extraction CSVs
results/summary/     Published consolidated CSVs
```

Historical notebooks, source revisions and original campaign definitions are retained for provenance. Do not remove or overwrite archived results, trained models or pinned manifests. New experimental runs should always use separate output directories.
