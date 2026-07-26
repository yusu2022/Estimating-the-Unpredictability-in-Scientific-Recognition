# Dual-Task Citation Peak Prediction

This repository contains the implementation of a dual-task regression framework for predicting two citation-peak-related outcomes of scientific publications. The framework combines textual, disciplinary, temporal, backward-citation, and bibliometric information in a shared multimodal architecture, followed by two task-specific prediction heads.

## Model overview

The main model (`BaseModel_V2`) uses:

- a frozen SciBERT encoder for title-and-abstract text;
- trainable embeddings for subject categories and publication years;
- an aggregated subject vector for backward citations;
- a vector of bibliometric features;
- residual fully connected blocks for modality encoding and task-specific prediction; and
- joint optimization of the two regression tasks with mean squared error loss.

The repository also includes simple mean-based baselines and tree-based regression baselines. The tree models replace SciBERT representations with TF-IDF text features while retaining the available disciplinary, temporal, backward-citation, and bibliometric inputs.

## Repository structure

```text
.
|-- main.py                    # Training and inference functions
|-- baseline_experiments.py    # Reproducible baseline experiments
|-- Utils/
|   |-- Dataset.py             # Dataset interface
|   |-- Evaluation.py          # Evaluation utilities
|   |-- Model.py               # Model definitions
|   `-- ...                    # Supporting utilities
|-- Data/                      # Local data directories (contents not distributed)
`-- Model/                     # Local checkpoints and results (contents not distributed)
```

## Environment

Python 3.10 or later is recommended. Install the principal dependencies with:

```bash
pip install torch transformers pandas pyarrow numpy scipy scikit-learn joblib tqdm
```

GPU-enabled PyTorch should be installed separately when training the deep learning model.

## Data preparation

The dataset is not included in this repository. Place the prepared Parquet dataset under `Data/TrainingData/` or provide a custom path when running the baseline script. Each observation must contain the split indicator (`train`, `val`, or `test`), two target variables, combined title-and-abstract text, subject and year codes, an aggregated backward-citation subject vector, and a bibliometric feature vector.

The model code expects the processed column names defined in `Utils/Dataset.py`. Users working with a different schema should adapt the dataset class accordingly.

## Running baseline experiments

Run all mean-based and tree-based baselines with:

```bash
python baseline_experiments.py --models all
```

By default, the script uses up to 5,000 TF-IDF features and evaluates models on the predefined test split. A custom dataset or output directory can be supplied with relative paths:

```bash
python baseline_experiments.py \
  --data-path Data/TrainingData/your_dataset.par \
  --output-dir Model/Baseline_Results/your_run \
  --models all
```

Each completed experiment is recorded immediately in both JSONL and CSV format. Existing completed experiments are skipped when the same configuration is resumed.

## Training the dual-task model

The model architecture is defined in `Utils/Model.py`, and the training and inference functions are provided in `main.py`. Before training, prepare a parameter dictionary containing the model, optimizer, scheduler, device, and data settings, then call `main(dic_parameters)`. The pretrained SciBERT identifier or local model directory is supplied through `ModelArgs["EncoderPath"]`.

All paths in `Utils/Path.py` are relative to the repository root and can be adjusted for a local setup.

## Reproducibility and outputs

Random seeds are controlled through `Utils/Random_Seed.py`. Dataset files, trained weights, serialized models, logs, and generated experiment results are excluded from version control. Directory placeholders are retained so that the expected project structure is available after cloning.

## Data availability

The source data and trained model artifacts are not distributed in this repository. Their availability is subject to the terms of the original data providers and the accompanying study.
