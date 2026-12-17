# Reproduction guide

Start with the [README](../README.md#quick-start) for dataset access, installation and a first run. Run commands from the repository root. This guide covers [data preparation](#1-data-preparation), [training](#2-training), [cluster jobs](#3-running-on-epfl-scitas), [results](#4-published-results), [reproduction](#5-reproducibility-and-evaluation) and [inference](#6-inference-and-analysis).

## Environment and optional diagnostics

| Environment | Installation |
|---|---|
| Local CPU (Linux/Windows) or Jed | `python -m pip install -r requirements-local.txt` |
| Izar (V100, CUDA 12.6 build) | `python -m pip install -r requirements-izar.txt` |
| Local NVIDIA GPU | [Install a CUDA build of PyTorch](../README.md#local-gpu), then install `requirements.txt` |
| Existing environment | [Check installed packages](../README.md#existing-environment) with `python scripts/check_environment.py` |
| macOS (CPU) | Select a compatible [PyTorch build](https://pytorch.org/get-started/previous-versions/) and install `requirements.txt` |

```bash
python -m pip check
python -m unittest discover -s tests
```

Check CUDA inside a GPU allocation. The example SVR runs on CPU. The quick start disables W&B. For other runs, use `--wandb-mode disabled`, `--wandb-mode offline` or sign in with `wandb login`. TabPFN and pretrained torchvision models can require additional weights or authentication. Historical audits check exact package versions against manifests.


### Private link setup

**Private link:** create a local `.env` once. On Linux/macOS or Izar:

```bash
umask 077
cp -n .env.example .env
chmod 600 .env
```

On Windows PowerShell:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` in the checkout where you run the downloader. Paste the entire private URL, including its token, between the quotes.

```dotenv
ZENODO_SHARE_LINK="PASTE_THE_COMPLETE_PRIVATE_URL_HERE"
```

The downloader reads the record number and token directly from this link. It does not look up the latest version. If a required ZIP is missing, request a link to a version containing that file. Each archive must match its SHA-256 checksum in the script, even when the record number changes. Keep the link out of Git, job scripts, logs and notebooks. Anyone holding a non-expiring link can access the files until it is revoked. The public DOI and personal API keys cannot replace the private link.

### Short local run

Use this optional 80-specimen run to diagnose installation or path problems before a long experiment. Its scores are unsuitable for model comparison.

Choose one data location before starting. For a local checkout:

```bash
python scripts/download_data.py --mode local --processed
python scripts/train.py --config configs/WL.yaml --only SVR__LF__raw --device cpu --wandb-mode disabled --smoke
```

Expect five folds, a `comparison.csv` under `results/cluster/WL/smoke/<run>/`, and `Final test untouched.` Remove `--smoke` for the full development run. Training writes CV results. Fitted deployment bundles are produced separately.

**External disk:** replace the download command above with one of the following. Use the same storage path for later downloads.

```bash
python scripts/download_data.py --mode local --storage "D:/AntData" --processed
```

```bash
python scripts/download_data.py --mode local --storage "/mnt/disk/AntData" --processed
```

External and Izar installs link `data/` to the chosen private directory. Windows may use a junction. Use a fresh checkout when switching locations. The installer refuses to replace existing datasets, checks each ZIP against its pinned SHA-256, removes temporary downloads and skips previously installed archives. Allow about 10 GB for installation and additional space for regenerated data and runs.

## 1. Data preparation

| Download option | Archive | Installed location | Contents |
|---|---|---|---|
| `--processed` | `Morphology_processed.zip` (610 MB) | `data/processed/unified_protocol/` | Features, partitions, metadata, masks and photos as arrays |
| `--raw` | `Morphology_raw.zip` (3.15 GB) | `data/Morphology/` | Photos, anatomical masks, measurements, annotations and supporting files |
| No selection (default) | Raw and processed data | Both data locations | Inputs for training and preprocessing |
| `--models` | `ant_trained_models.zip` (76 MB) | `data/trained_models/` | Fitted models and matching configuration |
| `--artifacts` | `ant_experiment_artifacts.zip` (26 MB) | `data/experiment_artifacts/` | Historical benchmark references, tuning trials, test predictions and baselines |
| `--all` | All available archives | Corresponding locations | Data, models and optional historical files |

The original AntWeb photos and supplied masks are under `images/original/` and `images/mask/`. The pipeline reads `mor_dig.RData` and `WL_digitalized.txt` from the same raw root. It also accepts these files directly under `data/`. It does not generate segmentations. Training rebases archived visual paths in memory, so leave the downloaded CSVs unchanged.

### Rebuild and compare

For a **raw-only** local installation, run these commands in a checkout with no existing processed dataset. This uses the historical automatic calibration CSVs in `extract_results/`.

```bash
python scripts/download_data.py --raw
python scripts/preprocess.py --workers 8
python scripts/train.py --config configs/WL.yaml --only SVR__LF__raw --device cpu --wandb-mode disabled
```

For **comparison with the archive**, start with a fresh checkout or a processed ZIP installed by the downloader. If you already generated `data/processed/unified_protocol/` from raw inputs, use a separate checkout and storage directory. The installer protects existing outputs. Each preprocessing run needs a new output directory.

```bash
python scripts/download_data.py --all
python scripts/preprocess.py --workers 8 --output data/processed/rebuilt
python scripts/compare_preprocessing.py
python scripts/train.py --config configs/WL.yaml --data data/processed/rebuilt --only SVR__LF__raw --device cpu --wandb-mode disabled
```

The comparison aligns specimen IDs, normalizes path prefixes, checks CSV values (numeric tolerance `rtol=1e-6`, `atol=1e-8`) and compares mask and photo arrays exactly. For another location pass `--reference PATH --rebuilt PATH`. A numerical match does not imply identical CSV hashes. Use the original processed archive for historical audits.

Expected contents of `Morphology_processed.zip` under `unified_protocol/` and of a full rebuild:

| Output | Expected result |
|---|---|
| `features.csv` | 3,506 rows and 3,265 columns, including IDs, paths and quality flags |
| `splits.csv` | Development folds of 561, 561, 561, 561 and 560 specimens, plus 702 test specimens |
| `errors.csv` | Eight existing entries for `casent0842631` and `casent0887689` (empty head masks and related failures) |
| `masks/` and `photos/` | 31,544 NumPy arrays in total |

Keep the two specimens in the cohort. Each target uses its own eligibility rules. Investigate any differences before substituting regenerated data.

### Preprocessing checks

The CLI matches profile images (`_p_1`), joins automatic and manual scales, checks historical WL eligibility and reconstructs the 80/20 split and five development folds from sorted IDs (seed 42). Physical calibration uses the automatic scale. The expected cohort is 3,506 specimens (2,804 development and 702 test). If archived `processed/wl/partitions.csv` or `processed/unified_protocol/splits.csv` exists under the data root, every ID, split and fold must match. Use `--reference-splits PATH` to supply another reference.

```bash
python scripts/preprocess.py --prepare-only --workers 8 --output data/processed/metadata_check
python scripts/preprocess.py --smoke --workers 4 --output data/processed/smoke_cli
```

Both checks evaluate eligibility on the full raw dataset. The first stops after metadata and partitions. The second extracts a small sample that cannot be used for training. Override locations with `--data-root`, `--rdata`, `--images`, `--annotations` or `--scales`. Use `--legacy-dir` only for old intermediate files. The `--path-root` and `--path-map OLD NEW` options support relocated legacy data.

### Optional scale extraction and ablation

The default preprocessing command uses the archived scale CSVs. To regenerate them from the original photographs, run the Python CLI below. Each output directory must be new. EasyOCR downloads its English recognition and detection weights on first use. On a cluster, make sure the weights are accessible to the compute node.

```bash
python scripts/extract_scales.py --smoke --output results/scales_sample
python scripts/extract_scales.py --output results/scales_new
python scripts/preprocess.py --scales results/scales_new --workers 8 --output data/processed/reproduction
```

Only the full extraction is suitable for preprocessing. Check `missing_report.csv` and compare the regenerated calibrations with `extract_results/` before using them as a historical reference. The extraction writes one CSV per collection. Images with unknown prefixes are listed without a calibration.

For the optional ablation, compare direct OCR (A), fallback voting (B), and refined bar detection with OCR corrections (C) against `WL_digitalized.txt`:

```bash
python scripts/analyze_scales.py --smoke --output results/ablation_sample
python scripts/analyze_scales.py --output results/ablation_new
```

This produces paired comparisons, bootstrap intervals, per-image and per-collection results, sensitivity tables and figures. Keep these outputs separate from the preprocessing inputs. Both OCR commands support `--data-root PATH`, `--device auto|cpu|cuda`, and either `--smoke` (three images) or `--limit N`. To run extraction on Izar after the setup in Section 3, use `sbatch --account="$ACCOUNT" jobs/extract_scales.sh --data-root /path/to/raw-data --output results/scales_izar`.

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

`configs/WL_full.yaml` already contains all 314 WL configurations. The first command below creates it if missing or validates an existing copy. The other commands list available experiments.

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

Training and tuning work from a source ZIP or shallow clone. The four YAML files in [configs/historical/](../configs/historical/) preserve the original eligibility rules and experiment order from revision `93100b29100dfaca9f06b464e1f6939d08fec731`. Add new experiments to the active configurations and leave these snapshots unchanged.

**Fresh checkout:** index 2 is the historical WL SVR with length features. It works without archived campaign directories. This example runs the baseline and one alternative with the full development cohort. Use a separate output directory for partial searches.

```bash
python scripts/tune.py --list
python scripts/tune.py --list --target WL
python scripts/tune.py --index 2 --limit 2 --device cpu --wandb-mode disabled --output results/check_tuning
```

**Choose an experiment.** The default search uses the historical benchmark definitions and supplied folds to reconstruct the common development cohort. The trainer checks that adding the tuning trials preserves the cohort before fitting. A dry run lists the plan without loading data.

```bash
python scripts/tune.py --target WL --model TabPFN__EFD_HOG_SIZES__raw --dry-run
python scripts/tune.py --target WL --model TabPFN__EFD_HOG_SIZES__raw --device cuda
```

`--model` accepts exact experiment names or registered model families. Filter with `--features` and `--cleaning`. Use `--limit` or `--smoke` for short runs. For a strict comparison against archived specimen IDs and folds, supply `--reference-root PATH` explicitly. This optional mode validates the reference campaign before fitting.

Tuning uses the active per-target YAML and the checked-in historical definitions. To tune an additional WL configuration, append it to `configs/WL.yaml` while preserving the original entries.

## 3. Running on EPFL SCITAS

| Cluster | Partition | Workload |
|---|---|---|
| [Jed](https://scitas-doc.epfl.ch/supercomputers/jed/) | `academic` for students; other authorized partitions for research | CPU preprocessing and classical regressors |
| [Izar](https://scitas-doc.epfl.ch/supercomputers/izar/) | `gpu` | TabPFN, neural networks and final evaluation/inference |

### Izar from a clean checkout

Use [SCITAS's Izar connection instructions](https://scitas-doc.epfl.ch/supercomputers/izar/) and SSH to `USERNAME@izar.hpc.epfl.ch`. Follow the [installation and access instructions](../README.md#before-you-start) in a **new checkout**. Install `requirements-izar.txt` before downloading data. Reuse an existing compatible environment by activating it first. Choose a new private directory on scratch so the check cannot pick up an earlier dataset.

```bash
umask 077
mkdir -p logs
export ACCOUNT=your-authorized-slurm-account
export ANT_CONDA_ENV="${CONDA_PREFIX:?Activate the project environment first}"
export CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
export WANDB_MODE=disabled
STORE="$(mktemp -d "${SCRATCH:-/scratch/izar/$USER}/ant-repro.XXXXXXXX")" &&
python scripts/download_data.py --mode izar --storage "$STORE" --all
```

If the ZIPs are already on Izar, append `--archives /path/to/zips` to the Python command. Keep the same `STORE` for retries. For a normal reusable installation, omit `--storage "$STORE"` and use the default `$SCRATCH/ant-morphology-prediction/data` (or `/scratch/izar/$USER/ant-morphology-prediction/data`).

#### Quick GPU check with TabPFN

Use the processed data from the previous step. This optional check runs five WL folds on 80 development specimens. It fits SVR on CPU, trains MaskCNN for up to two epochs on CUDA and evaluates pretrained TabPFN V3.5 Fast on CUDA. TabPFN's `fit_preprocessors` mode prepares the context for each fold without updating the network weights. Use the full development runs for score comparisons.

On a new account, sign in at [Prior Labs](https://ux.priorlabs.ai), review and accept the applicable model license under **Licenses**, then copy your own API key from [Account](https://ux.priorlabs.ai/account). The first run needs network access to download the weights. The token is separate from the Zenodo link. Keep it out of Git, scripts, command history and logs.

From the same Bash session on Izar, with the environment and `ACCOUNT` set above, run:

```bash
read -rsp "Prior Labs API key: " TABPFN_TOKEN
echo
export TABPFN_TOKEN
sbatch --account="$ACCOUNT" jobs/smoke_gpu.sh
unset TABPFN_TOKEN
```

Slurm inherits the exported variable at submission. If the account already has the weights and working authentication, run just the `sbatch` line. For a local run, export the variable in the shell that launches Python and unset it afterwards. On Windows PowerShell use `$env:TABPFN_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'Prior Labs API key' -AsSecureString)).Password` and then `Remove-Item Env:TABPFN_TOKEN` after the run.

Check `logs/ant-smoke-<job_id>.out` for `Three-model smoke check passed` and inspect the matching `.err` on failure. Results are under `results/reproduction/smoke-<job_id>/{cpu,gpu}/WL/smoke/`. If authentication fails, verify the license and key for the same account. The rebuild below works independently of this check.

#### Rebuild from raw data

After installation, submit the check from the repository root:

```bash
sbatch --account="$ACCOUNT" jobs/reproduce_izar.sh
squeue -u "$USER"
```

The job checks CUDA, rebuilds all features from the raw dataset using Git's scale CSVs, compares them with the processed ZIP, runs full WL SVR cross-validation, tests MaskCNN on CUDA and runs two WL tuning trials. It stops at the first failure. With `--raw` only, the archive comparison is skipped. For a fresh OCR run, follow [scale extraction](#optional-scale-extraction-and-ablation) separately. This job does not need TabPFN credentials or fitted models.

Look for `Reproduction check passed` in `logs/ant-rebuild-<job_id>.out`. Check the matching `.err` on failure. Rebuilt data lives in `data/processed/rebuilt-<job_id>/` and metrics in `results/reproduction/<job_id>/`. Each submission uses new output paths. Allow extra scratch space for the rebuild.

### Individual Slurm jobs

Connect to `USERNAME@jed.hpc.epfl.ch` or `USERNAME@izar.hpc.epfl.ch`. From the repository root on the selected cluster:

```bash
mkdir -p logs
export ACCOUNT=your-authorized-slurm-account
export DATA="$PWD/data/processed/unified_protocol"
export WANDB_MODE=disabled
```

Use the actual Slurm account assigned to you; no account is hard-coded in the job scripts. The jobs activate the `ant-morphology` Conda environment by default. Override `ANT_CONDA_ENV` or `CONDA_SH` if needed. `/scratch` is cluster-specific, so a dataset on Izar scratch must be copied to Jed or made accessible through authorized shared storage. See [SCITAS storage documentation](https://scitas-doc.epfl.ch/storage/file-system/). Keep durable copies of data, models and results outside temporary scratch.

### Preprocessing — Jed

Use a raw-only installation for these commands. If you already installed the processed archive, first set `export DATA="$PWD/data/processed/rebuilt"` to protect it.

```bash
sbatch --account="$ACCOUNT" jobs/preprocess.sh --smoke --output data/processed/smoke_jed
sbatch --account="$ACCOUNT" --cpus-per-task=8 jobs/preprocess.sh --output "$DATA"
```

The number of workers defaults to the allocated CPU count. The full output directory must not exist yet. Provide path mappings if the raw image paths have changed.

### Training — Jed (CPU)

```bash
sbatch --account="$ACCOUNT" jobs/training_cpu.sh configs/WL.yaml --only SVR__LF__raw --data "$DATA"
```

### Training — Izar (GPU)

```bash
sbatch --account="$ACCOUNT" --mem=40G jobs/training.sh configs/WL_full.yaml --only TabPFN__EFD_HOG_SIZES__raw --data "$DATA"
```

The scripts also accept the legacy target shorthand, e.g. `jobs/training.sh HL`. Select a different configuration with the first argument and choose experiments using `--only`. The complete WL catalogue should be generated first. For an entire published target benchmark, select CPU and GPU experiments separately from the same catalogue so that both groups retain its common cohort. For example, on Jed:

```bash
python scripts/benchmark_catalogue.py --write-wl
mapfile -t EXPERIMENTS < <(python scripts/benchmark_catalogue.py --target WL --device cpu --names)
test "${#EXPERIMENTS[@]}" -gt 0 && sbatch --account="$ACCOUNT" --mem=40G jobs/training_cpu.sh configs/WL_full.yaml --only "${EXPERIMENTS[@]}" --data "$DATA" --output results/reproduction/benchmark
```

On Izar, use `--device cuda` in the catalogue command and `jobs/training.sh`. For HL, EL or TL use the respective target YAML. Resource requests can be overridden with `sbatch` options such as `--time`; a whole benchmark may require splitting into smaller jobs. Do not assume wall-clock durations are comparable between clusters.

For `WL_full.yaml`, request 40 GB of host memory even with `--only`. The script computes eligibility across all 314 entries before selecting the requested experiments. On Izar the CPU runs exceeded 20 GB during this step. The CPU example above uses Jed's partition. On Izar, use the account's permitted CPU partition and QoS for CPU-only jobs.

### Tuning

These examples need the processed data. Set `DATA` to its directory, for example `export DATA="$PWD/data/processed/unified_protocol"`.

```bash
# Jed
sbatch --account="$ACCOUNT" jobs/tuning_cpu.sh --target WL --model SVR__PROJECTED__raw --data "$DATA"
# Izar
sbatch --account="$ACCOUNT" jobs/tuning.sh --target WL --model TabPFN__EFD_HOG_SIZES__raw --data "$DATA"
```

Use `--output` to keep experiments separate. For campaigns intended for the historical audit in Section 5, include `--reference-root` with the complete benchmark references.

### Inference — Izar

Install the Zenodo models with `python scripts/download_data.py --mode izar --models`. Prefer Izar when predicting the full dataset. A local 8 GB GPU reached its memory limit in our tests.

```bash
sbatch --account="$ACCOUNT" jobs/prediction.sh --input /path/to/features.csv --data "$DATA" --models data/trained_models --config data/trained_models/final.yaml --target all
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

Training, tuning and report generation work from a source ZIP. Only the optional historical source audit below requires Git history and archived campaign files. It compares each campaign with its committed source code. Use a full clone for that procedure.

### Audit the published selection (no retraining)

Use a full Git clone and the Izar environment from `requirements-izar.txt`. This check compares package versions, including the CUDA build, with the original manifests. Use the processed ZIP from Zenodo. Regenerated input files can have different hashes.

```bash
python scripts/download_data.py --mode izar --processed
python scripts/download_data.py --mode izar --artifacts
python scripts/evaluate.py --audit --artifacts data/experiment_artifacts
```

For offline installation of `ant_experiment_artifacts.zip`, use the ZIP from the same dataset version as your other archives. Replace the second command with `python scripts/download_data.py --mode izar --artifacts --archives "/path/to/zip-folder"`. For local installation use `--mode local`. The archive includes the four benchmark references under `cluster/` and 31 tuning campaigns under `tuning_combined/`. The audit writes `results/audit_check/tuning_audit.csv` and `audit.json`. The published comparison remains unchanged.

The audit checks the data hashes, source revisions, package versions, hyperparameters, cohorts, five-fold assignments, metrics and out-of-fold predictions. It does not train or evaluate on the test set.

### Reproduce development experiments from scratch

Retraining can change the ranking of closely matched neural network trials. In a full Izar rerun, WL, HL and TL selected the published trials, while EL selected ResNet18 trial 006 instead of 010. The new EL test MAE was 0.05280 mm versus the published 0.05173 mm. Use validation scores for selection and keep the historical test results separate. To check the original predictions, use the matching archived models and the verification command in Section 6.

For ordinary tuning, use [Hyperparameter tuning](#hyperparameter-tuning). The remaining steps apply to recreating the audited selection. Use a separate checkout and results root. Train each complete target configuration in a single benchmark campaign. Set the new reference IDs in `configs/tuning.yaml` in this checkout. Pass `--reference-root results/reproduction/reference --output results/reproduction/tuning` to each tuning invocation. Keep the original search spaces, eligibility rules and seeds.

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

Install the fitted models from Zenodo and predict from processed inputs. On Izar, add `--mode izar` to the download command and run prediction on a GPU node.

```bash
python scripts/download_data.py --models
python scripts/predict.py --input /path/to/features.csv --data /path/to/processed-data --models data/trained_models --config data/trained_models/final.yaml --target all --device cuda
```

A fitted model bundle includes the target subdirectories, model artifacts, their `config.json`, `model_status.json`, `complete.json` and matching frozen YAML. Load trusted serialized objects only. The current predictor supports the published TabPFN and ResNet18 models; it does not automatically deploy arbitrary CV experiments.

Prediction requires a feature CSV with unique `specimen_id` values and the exact required numerical columns. EL also requires compatible `head_photo_file` arrays. Ground-truth lengths are not needed. The historical preprocessing CLI reconstructs the labeled study dataset; it is not a general raw-image inference tool. For new specimens, prepare equivalent calibrated features and visual inputs before prediction. Results are saved in timestamped directories under `results/inference/` (`predictions.csv`, `coverage.csv`).

The Zenodo bundle includes the same `final.yaml` as `configs/final.yaml`. Pass the matching configuration explicitly. Otherwise the predictor can select a different YAML shipped inside an older bundle. For example, the published WL experiment is `TabPFN__EFD_HOG_SIZES__raw__tune_002`. Its model, configuration, metrics and reference predictions must come from the same run. If verification reports a mismatch, restore the matching artifacts before proceeding.

### Reproduce the report figures

Use `--all` to install the raw, processed and model archives. Regeneration works without the optional historical files. The script reads processed features, splits and fitted models. It reconstructs eligibility from the historical definitions, runs inference on the test cohort, fits the ten baselines on development data and writes the comparison tables. The notebook uses the development summary CSVs already in Git and raw photographs for outlier examples.

Choose one preparation command. On Izar use the [configured shell](../README.md#izar) and wait for the job to finish. [Authenticate TabPFN](../README.md#tabpfn-authentication) first.

```bash
# Local
python scripts/prepare_report.py --device cpu

# Izar
sbatch --account="$ACCOUNT" jobs/report.sh
```

The script prints each regenerated MAE alongside the published score and saves the differences in `score_comparison.csv`. Small differences can occur across devices and dependency versions. It writes a new `results/report_inputs/` directory and leaves `results/final/` unchanged. For another run, pass `--output PATH` and set `ANT_REPORT_INPUTS` to the absolute path of that directory before launching Jupyter.

Run the notebook from the repository root on a workstation or inside a CPU allocation with the project environment active.

```bash
python -m jupyter nbconvert --execute --to notebook --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=240 --output-dir results/report_inputs --output 07_report_figures_executed notebooks/analysis/07_report_figures.ipynb
```

Under the input directory, expect 14 PNG/PDF pairs in `analysis/report_figures/` and four CSV/LaTeX table pairs in `analysis/report_tables/`. Keep the outputs private.

### Optional comparison with original predictions

Install `--processed`, `--models` and [`--artifacts`](#audit-the-published-selection-no-retraining). The model files in `data/trained_models/` and the original predictions in `data/experiment_artifacts/final/` are loaded separately. Select one command for your environment.

```bash
# Local CPU
python scripts/predict.py --verify --device cpu --target all

# Izar
sbatch --account="$ACCOUNT" jobs/prediction.sh --verify --target all
```

To use the legacy `ant_report_data.tar.gz` instead, install it with `python scripts/install_report_data.py /path/to/ant_report_data.tar.gz` and pass `--reference results/final` to the prediction command.

Verification compares each prediction at absolute and relative tolerances of 0.0001. Read `results/inference/<run>/verification.csv` for maximum differences and counts outside tolerance. On a laptop RTX 4070, EL passed this check. WL, HL and TL had similar aggregate errors but some individual TabPFN predictions exceeded the tolerance. Comparing a model against its own regenerated predictions would only test repeatability.

For figures based on the original predictions, set `ANT_REPORT_INPUTS` to the absolute path of `data/experiment_artifacts/` (or `results/` for the legacy archive) before launching Jupyter. For example, from the repository root in Bash, run `export ANT_REPORT_INPUTS="$PWD/data/experiment_artifacts"`. Execute the notebook above using `--output-dir results/analysis`. Figures and tables are saved under `$ANT_REPORT_INPUTS/analysis/`. Unset the variable to return to regenerated inputs.
