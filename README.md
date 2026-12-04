# strat

This project is an experimental framework for stratification strategies on benchmark TSF datasets. It treats each time series as one independent sample, trains forecasting models fold by fold, and evaluates both forecasting accuracy and how balanced each split is compared with the full dataset.

## Research problem

Random cross-validation can produce unrepresentative folds when a forecasting dataset contains heterogeneous series. This framework compares random, feature-based, embedding-based, distributional and centroid-based stratification while measuring both forecast error and split balance.

```mermaid
flowchart LR
    A[TSF datasets] --> B[Windows and masks]
    B --> C[Series representation]
    C --> D[Stratification strategy]
    D --> E[Fold-specific model training]
    E --> F[Forecast metrics]
    D --> G[Split-quality metrics and UMAP]
```

## Representative experiment artifact

The repository includes completed `car_parts_old` runs across four model families and six splitting strategies. For DLinear, the feature-FINCH run records mean MAE **0.5842**, RMSE **1.0946** and sMAPE **177.93**. These values demonstrate the experiment pipeline; they are not a claim that one splitter generalizes best across all datasets.

![UMAP visualization of feature-FINCH fold assignments](results/car_parts_old/dlinear/feature_finch/split_umap.png)

## What It Does

- Loads `.tsf` benchmark datasets from `data/` using `configs/datasets.yaml`.
- Builds fixed-length or padded/masked forecasting windows.
- Splits series with random, feature-based, embedding-based, distributional, or
  centroid-based strategies.
- Trains one model per fold.
- Saves forecast metrics and split-quality metrics under `results/`.

## Project Layout

```text
strat/
|-- configs/
|   `-- datasets.yaml        # Dataset paths, horizons, context lengths
|-- models/                  # LSTM, DLinear, PatchTST, TimesNet-inspired model
|-- src/
|   |-- data.py              # TSF loading and window creation
|   |-- metrics.py           # Forecast and split metrics
|   `-- train.py             # Main experiment runner
|-- stratifiers/             # Splitter implementations
|-- tables.py                # Export result summary tables
|-- pyproject.toml
|-- requirements.txt
`-- uv.lock
```

## Setup

Install `uv`, then create the project environment:

```bash
cd strat
uv sync --dev
```

If you prefer the usual `pip install` workflow, create a virtual environment
and install the requirements file instead:

```bash
cd Strat_master_thesis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Development commands can be run through `uv run ...`, so Poe does not need to be installed globally.

Run commands either through `uv run ...` or from the activated `.venv`.

## Data

Datasets are configured in `configs/datasets.yaml`. The current dataset keys are:

- `car_parts`
- `hospital`
- `kaggle_web_traffic`
- `m3_monthly`
- `m3_quarterly`
- `m3_yearly`
- `m4_monthly`
- `m4_quarterly`
- `m4_yearly`
- `nn5_daily`

Each entry points to a `.tsf` file inside `data/`, plus its forecast horizon,
frequency, context length, and masking setting. Put the TSF files at the paths
listed in the config before running experiments.

## Run An Experiment

Basic command:

```bash
uv run python src/train.py \
  --dataset m4_yearly \
  --model lstm \
  --split random \
  --epochs 50 \
  --batch-size 32 \
  --lr 0.001 \
  --n-splits 5 \
  --plot-split
```

Available models:

- `lstm`
- `dlinear`
- `patchtst`
- `timesnet`

Available split strategies from the training CLI:

- `random`
- `feature`
- `embedding`
- `distribution`
- `embedding_centroid`
- `feature_centroid`
- `feature_finch`

Useful options:

- `--config configs/datasets.yaml`: dataset config path
- `--seed 42`: random seed
- `--no-normalize`: train/evaluate without per-series normalization
- `--results-dir results`: output root directory
- `--plot-split`: save a UMAP plot of fold assignments when splitter features
  are available

Example with split visualization:

```bash
uv run python src/train.py \
  --dataset nn5_daily \
  --model timesnet \
  --split feature_finch \
  --epochs 100 \
  --plot-split
```

## Outputs

Each run writes to:

```text
results/<dataset>/<model>/<split>/
```

The main files are:

- `metrics.csv`: per-fold forecast metrics: MAE, RMSE, sMAPE
- `summary.json`: mean and standard deviation of forecast metrics
- `split_metrics.csv`: per-fold split-quality metrics, when available
- `split_summary.json`: aggregate split-quality metrics, when available
- `split_umap.png`: optional UMAP visualization from `--plot-split`


## Development

Format and lint:

```bash
uv run poe format
uv run poe lint
uv run poe ci_check
```

The project uses Ruff and Python `>=3.10,<4.0`.

## Notes

- TSF rows with missing values are skipped during loading.
- For datasets with `context_length: max` or `use_mask: true`, inputs are
  left-padded and include a second mask channel.
- Normalization is per series using the input window mean and standard
  deviation; predictions are inverse-normalized before metrics are calculated.

## Limitations and future work

- Bundled results currently represent a limited experiment subset and should not be treated as final thesis conclusions.
- Comparisons require identical seeds, folds, training budgets and dataset preprocessing.
- Missing TSF values are skipped during loading, which can change the evaluated population.
- Future work includes completing the benchmark matrix, statistical comparison across datasets, ablation studies and a consolidated results report.
