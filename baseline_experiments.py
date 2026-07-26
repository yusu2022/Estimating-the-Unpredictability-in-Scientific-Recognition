from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeRegressor


TARGET_COLUMNS = ["SB_T", "PS_Tam"]
TARGET_NAMES = ["T_a", "PSC"]
FEATURE_COLUMNS = [
    "Text",
    "ref_subfield_vec",
    "field_code",
    "year_code",
    "bib_vector",
]
SIMPLE_BASELINES = ["global_mean", "field_mean", "year_mean", "field_year_mean"]
TREE_BASELINES = ["decision_tree", "random_forest", "extra_trees"]
ALL_BASELINES = SIMPLE_BASELINES + TREE_BASELINES


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run simple and tree-based baselines for the dual-task regression model."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=project_root / "Data" / "TrainingData" / "TrainingSet_V2.par",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "Model" / "Baseline_Results" / "TrainingSet_V2_tfidf5000",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_BASELINES + ["all"],
        default=["all"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--min-df", type=int, default=5)
    parser.add_argument("--ngram-max", type=int, choices=[1, 2], default=2)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=24)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--max-samples", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-test-rows", type=int, default=0)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    return parser.parse_args()


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "baseline_run.log", encoding="utf-8"),
        ],
    )


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_write_json(path: Path, payload: dict) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def result_paths(output_dir: Path) -> tuple[Path, Path]:
    return output_dir / "results.jsonl", output_dir / "results.csv"


def load_result_records(jsonl_path: Path) -> list[dict]:
    if not jsonl_path.exists():
        return []
    records = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            logging.warning("Ignoring an incomplete JSONL record: %s", line[:120])
    return records


def completed_experiments(jsonl_path: Path) -> set[str]:
    return {
        row["experiment"]
        for row in load_result_records(jsonl_path)
        if row.get("status") == "completed"
    }


def record_result(output_dir: Path, payload: dict) -> None:
    jsonl_path, csv_path = result_paths(output_dir)
    line = json.dumps(payload, ensure_ascii=False, default=json_default)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    latest_by_experiment = {}
    for row in load_result_records(jsonl_path):
        latest_by_experiment[row["experiment"]] = row
    summary = pd.json_normalize(list(latest_by_experiment.values()))
    temp_csv = csv_path.with_suffix(".csv.tmp")
    summary.to_csv(temp_csv, index=False, encoding="utf-8-sig")
    os.replace(temp_csv, csv_path)
    logging.info("Result saved immediately: %s", csv_path)


def build_run_config(args: argparse.Namespace) -> dict:
    return {
        "data_path": str(args.data_path.resolve()),
        "seed": args.seed,
        "max_features": args.max_features,
        "min_df": args.min_df,
        "ngram_max": args.ngram_max,
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "max_samples": args.max_samples,
        "max_train_rows": args.max_train_rows,
        "max_test_rows": args.max_test_rows,
        "target_columns": TARGET_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,
    }


def verify_run_config(output_dir: Path, config: dict) -> str:
    config_path = output_dir / "run_config.json"
    config_text = json.dumps(config, sort_keys=True, default=json_default)
    run_id = hashlib.sha256(config_text.encode("utf-8")).hexdigest()[:12]
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("config") != config:
            raise RuntimeError(
                f"Output directory already contains a different configuration: {output_dir}. "
                "Choose another --output-dir to prevent mixed results."
            )
    else:
        atomic_write_json(
            config_path,
            {
                "run_id": run_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "config": config,
            },
        )
    return run_id


def load_data(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = TARGET_COLUMNS + FEATURE_COLUMNS + ["Type"]
    logging.info("Loading selected columns from %s", args.data_path)
    data = pd.read_parquet(
        args.data_path,
        columns=columns,
        filters=[("Type", "in", ["train", "test"])],
    )
    train = data.loc[data["Type"] == "train"].reset_index(drop=True)
    test = data.loc[data["Type"] == "test"].reset_index(drop=True)
    del data
    if args.max_train_rows:
        train = train.head(args.max_train_rows).copy()
    if args.max_test_rows:
        test = test.head(args.max_test_rows).copy()
    if train.empty or test.empty:
        raise ValueError(f"Empty split detected: train={len(train)}, test={len(test)}")
    logging.info("Loaded train=%s and test=%s rows", f"{len(train):,}", f"{len(test):,}")
    return train, test


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    metrics = {}
    for index, target_name in enumerate(TARGET_NAMES):
        truth = y_true[:, index]
        prediction = y_pred[:, index]
        mse = mean_squared_error(truth, prediction)
        metrics[f"{target_name}_mse"] = mse
        metrics[f"{target_name}_rmse"] = np.sqrt(mse)
        metrics[f"{target_name}_mae"] = mean_absolute_error(truth, prediction)
        metrics[f"{target_name}_r2"] = r2_score(truth, prediction)
    metrics["mean_mse"] = np.mean([metrics["T_a_mse"], metrics["PSC_mse"]])
    metrics["mean_r2"] = np.mean([metrics["T_a_r2"], metrics["PSC_r2"]])
    return metrics


def global_mean_predictions(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    means = train[TARGET_COLUMNS].mean().to_numpy(dtype=np.float64)
    return np.tile(means, (len(test), 1))


def grouped_mean_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    group_columns: list[str],
) -> np.ndarray:
    global_means = train[TARGET_COLUMNS].mean()
    grouped = train.groupby(group_columns, observed=True)[TARGET_COLUMNS].mean().reset_index()
    predictions = test[group_columns].merge(grouped, on=group_columns, how="left")[TARGET_COLUMNS]

    if group_columns == ["field_code", "year_code"]:
        field_means = train.groupby("field_code", observed=True)[TARGET_COLUMNS].mean()
        year_means = train.groupby("year_code", observed=True)[TARGET_COLUMNS].mean()
        for target in TARGET_COLUMNS:
            field_fallback = test["field_code"].map(field_means[target])
            year_fallback = test["year_code"].map(year_means[target])
            predictions[target] = (
                predictions[target]
                .fillna(field_fallback)
                .fillna(year_fallback)
                .fillna(global_means[target])
            )
    else:
        for target in TARGET_COLUMNS:
            predictions[target] = predictions[target].fillna(global_means[target])
    return predictions.to_numpy(dtype=np.float64)


def stack_vector_column(series: pd.Series, expected_dim: int, name: str) -> np.ndarray:
    if series.isna().any():
        raise ValueError(f"{name} contains missing values")
    matrix = np.stack(series.to_numpy()).astype(np.float32, copy=False)
    if matrix.ndim != 2 or matrix.shape[1] != expected_dim:
        raise ValueError(f"Unexpected {name} shape: {matrix.shape}; expected (*, {expected_dim})")
    return matrix


def build_tree_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict]:
    start = time.time()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, args.ngram_max),
        max_features=args.max_features,
        min_df=args.min_df,
        max_df=0.995,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    train_text = train["Text"].fillna("").astype(str).to_numpy()
    test_text = test["Text"].fillna("").astype(str).to_numpy()
    logging.info("Fitting TF-IDF vectorizer")
    x_text_train = vectorizer.fit_transform(train_text)
    x_text_test = vectorizer.transform(test_text)

    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    x_cat_train = one_hot.fit_transform(train[["field_code", "year_code"]])
    x_cat_test = one_hot.transform(test[["field_code", "year_code"]])

    x_ref_train = sparse.csr_matrix(
        stack_vector_column(train["ref_subfield_vec"], 284, "ref_subfield_vec")
    )
    x_ref_test = sparse.csr_matrix(
        stack_vector_column(test["ref_subfield_vec"], 284, "ref_subfield_vec")
    )
    x_bib_train = sparse.csr_matrix(stack_vector_column(train["bib_vector"], 11, "bib_vector"))
    x_bib_test = sparse.csr_matrix(stack_vector_column(test["bib_vector"], 11, "bib_vector"))

    x_train = sparse.hstack(
        [x_text_train, x_ref_train, x_cat_train, x_bib_train],
        format="csr",
        dtype=np.float32,
    )
    x_test = sparse.hstack(
        [x_text_test, x_ref_test, x_cat_test, x_bib_test],
        format="csr",
        dtype=np.float32,
    )
    manifest = {
        "tfidf_features": int(x_text_train.shape[1]),
        "backward_subject_features": 284,
        "categorical_one_hot_features": int(x_cat_train.shape[1]),
        "bibliometric_features": 11,
        "total_features": int(x_train.shape[1]),
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "build_seconds": time.time() - start,
    }
    atomic_write_json(output_dir / "feature_manifest.json", manifest)
    if args.save_models:
        joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.joblib", compress=3)
        joblib.dump(one_hot, output_dir / "categorical_encoder.joblib", compress=3)
    logging.info("Combined sparse feature matrices: train=%s, test=%s", x_train.shape, x_test.shape)
    return x_train, x_test, manifest


def create_tree_model(name: str, args: argparse.Namespace):
    common = {
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "random_state": args.seed,
    }
    if name == "decision_tree":
        return DecisionTreeRegressor(**common)
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_features="sqrt",
            max_samples=args.max_samples,
            n_jobs=args.n_jobs,
            verbose=1,
            **common,
        )
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=args.n_estimators,
            max_features="sqrt",
            bootstrap=True,
            max_samples=args.max_samples,
            n_jobs=args.n_jobs,
            verbose=1,
            **common,
        )
    raise KeyError(name)


def run_and_record(
    experiment: str,
    prediction_function: Callable[[], np.ndarray],
    y_test: np.ndarray,
    output_dir: Path,
    run_id: str,
    metadata: dict | None = None,
) -> bool:
    logging.info("Starting experiment: %s", experiment)
    started = time.time()
    base_payload = {
        "run_id": run_id,
        "experiment": experiment,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    if metadata:
        base_payload.update(metadata)
    try:
        predictions = prediction_function()
        if predictions.shape != y_test.shape:
            raise ValueError(
                f"Prediction shape mismatch for {experiment}: {predictions.shape} vs {y_test.shape}"
            )
        payload = {
            **base_payload,
            "status": "completed",
            "duration_seconds": time.time() - started,
            "n_test": len(y_test),
            **evaluate_predictions(y_test, predictions),
        }
        record_result(output_dir, payload)
        logging.info("Completed experiment: %s", experiment)
        return True
    except Exception as exc:
        payload = {
            **base_payload,
            "status": "failed",
            "duration_seconds": time.time() - started,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        record_result(output_dir, payload)
        logging.exception("Experiment failed and was recorded: %s", experiment)
        return False


def main() -> None:
    args = parse_args()
    args.data_path = args.data_path.resolve()
    args.output_dir = args.output_dir.resolve()
    configure_logging(args.output_dir)
    selected = ALL_BASELINES if "all" in args.models else list(dict.fromkeys(args.models))
    config = build_run_config(args)
    run_id = verify_run_config(args.output_dir, config)
    jsonl_path, _ = result_paths(args.output_dir)
    completed = set() if args.rerun_completed else completed_experiments(jsonl_path)
    pending = [name for name in selected if name not in completed]
    if not pending:
        logging.info("All selected experiments are already complete")
        return

    train, test = load_data(args)
    y_train = train[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test[TARGET_COLUMNS].to_numpy(dtype=np.float64)
    common_metadata = {"n_train": len(train), "seed": args.seed}

    simple_functions = {
        "global_mean": lambda: global_mean_predictions(train, test),
        "field_mean": lambda: grouped_mean_predictions(train, test, ["field_code"]),
        "year_mean": lambda: grouped_mean_predictions(train, test, ["year_code"]),
        "field_year_mean": lambda: grouped_mean_predictions(
            train, test, ["field_code", "year_code"]
        ),
    }
    for name in SIMPLE_BASELINES:
        if name in pending:
            run_and_record(
                name,
                simple_functions[name],
                y_test,
                args.output_dir,
                run_id,
                common_metadata,
            )

    pending_trees = [name for name in TREE_BASELINES if name in pending]
    if pending_trees:
        x_train, x_test, manifest = build_tree_features(train, test, args, args.output_dir)
        tree_metadata = {**common_metadata, "n_features": manifest["total_features"]}
        for name in pending_trees:
            model = create_tree_model(name, args)

            def fit_predict(current_model=model):
                current_model.fit(x_train, y_train)
                return current_model.predict(x_test)

            success = run_and_record(
                name,
                fit_predict,
                y_test,
                args.output_dir,
                run_id,
                tree_metadata,
            )
            if success and args.save_models:
                joblib.dump(model, args.output_dir / f"{name}.joblib", compress=3)
            del model
            gc.collect()

    logging.info("Requested baseline suite finished. Results: %s", args.output_dir)


if __name__ == "__main__":
    main()
