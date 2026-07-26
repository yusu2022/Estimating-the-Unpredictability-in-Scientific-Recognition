import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming inference for Sleeping Beauty project.")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--input-path", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--stream-batch-rows", type=int, default=4096)
    parser.add_argument("--predict-batch-size", type=int, default=64)
    parser.add_argument("--log-every-seconds", type=int, default=60)
    parser.add_argument("--drop-text", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit-rows", type=int, default=0)
    return parser.parse_args()


def log_event(**payload) -> None:
    payload["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def resolve_defaults(args: argparse.Namespace) -> argparse.Namespace:
    coding_root = Path("/data/coding")
    if args.project_root is None:
        matches = sorted(coding_root.glob("*clean"))
        if not matches:
            raise FileNotFoundError("Cannot auto-discover project root under /data/coding/*clean")
        args.project_root = matches[0]
    if args.input_path is None:
        args.input_path = args.project_root / "Data" / "TestingData" / "TestingSet_V2.par"
    if args.model_dir is None:
        model_root = args.project_root / "Model" / "Model_Data"
        candidates = sorted([p for p in model_root.iterdir() if p.is_dir() and p.name.startswith("BaseModel_V2_TrainingSet_V2_")])
        if not candidates:
            raise FileNotFoundError(f"Cannot find model dir under {model_root}")
        args.model_dir = candidates[-1]
    if args.output_path is None:
        args.output_path = args.project_root / "Data" / "TestingData" / "TestingSet_V2_Result_Stream.par"
    return args


def load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_model(project_root: Path, model_dir: Path, device_override: str | None):
    random_seed_module = load_module_from_path("sb_random_seed", project_root / "Utils" / "Random_Seed.py")
    model_module = load_module_from_path("sb_model", project_root / "Utils" / "Model.py")
    set_random = getattr(random_seed_module, "set_random")

    params = json.load(open(model_dir / "dic_parameters.json", "r", encoding="utf-8"))
    set_random(params["Seed"])
    model_args = params["ModelArgs"].copy()
    model_args["Device"] = device_override or model_args["Device"]
    encoder_path = Path(model_args["EncoderPath"])
    if not encoder_path.is_absolute():
        encoder_path = (project_root / encoder_path).resolve()
    model_args["EncoderPath"] = str(encoder_path)
    model_cls = getattr(model_module, params["ModelName"], None)
    if model_cls is None:
        raise KeyError(f"Unknown model class: {params['ModelName']}")
    model = model_cls(**model_args).to(model_args["Device"])
    state = torch.load(model_dir / "model_parameters.pth", map_location=model_args["Device"])
    model.load_state_dict(state)
    model.eval()
    return model, params, model_args["Device"]


def batch_to_model_inputs(df: pl.DataFrame):
    batch_size = df.height
    zeros = torch.zeros(batch_size, dtype=torch.float32)
    texts = df["Text"].to_list()
    ref_subfield_vec = torch.tensor(df["ref_subfield_vec"].to_list(), dtype=torch.float32)
    field_code = torch.tensor(df["field_code"].to_list(), dtype=torch.long)
    year_code = torch.tensor(df["year_code"].to_list(), dtype=torch.long)
    bib_vector = torch.tensor(df["bib_vector"].to_list(), dtype=torch.float32)
    return zeros, zeros, texts, ref_subfield_vec, field_code, year_code, bib_vector


def predict_in_chunks(model, df: pl.DataFrame, predict_batch_size: int):
    pred1_all = []
    pred2_all = []
    for start in range(0, df.height, predict_batch_size):
        chunk = df.slice(start, predict_batch_size)
        inputs = batch_to_model_inputs(chunk)
        pred1, pred2 = model.test(*inputs)
        pred1_all.extend(pred1.detach().cpu().to(torch.float32).tolist())
        pred2_all.extend(pred2.detach().cpu().to(torch.float32).tolist())
    return pred1_all, pred2_all


def maybe_drop_text(df: pl.DataFrame, drop_text: bool) -> pl.DataFrame:
    if drop_text and "Text" in df.columns:
        return df.drop("Text")
    return df


def main() -> None:
    args = resolve_defaults(parse_args())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    model, params, device = build_model(args.project_root, args.model_dir, args.device)
    parquet_file = pq.ParquetFile(str(args.input_path))
    total_rows = parquet_file.metadata.num_rows

    log_event(
        event="startup",
        input_path=str(args.input_path),
        model_dir=str(args.model_dir),
        output_path=str(args.output_path),
        total_rows=total_rows,
        stream_batch_rows=args.stream_batch_rows,
        predict_batch_size=args.predict_batch_size,
        device=device,
        drop_text=args.drop_text,
        limit_rows=args.limit_rows,
    )

    writer = None
    processed_rows = 0
    batch_index = 0
    start_time = time.time()
    last_log_time = start_time

    with torch.no_grad():
        for record_batch in parquet_file.iter_batches(batch_size=args.stream_batch_rows):
            batch_index += 1
            df = pl.from_arrow(record_batch)
            if args.limit_rows:
                remaining = args.limit_rows - processed_rows
                if remaining <= 0:
                    break
                df = df.slice(0, remaining)

            pred1_list, pred2_list = predict_in_chunks(model, df, args.predict_batch_size)
            out_df = maybe_drop_text(
                df.with_columns(
                    pl.Series("distance1_pred", pred1_list),
                    pl.Series("distance2_pred", pred2_list),
                ),
                args.drop_text,
            )

            table = out_df.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(str(args.output_path), table.schema, compression="zstd")
            writer.write_table(table)

            processed_rows += out_df.height
            now = time.time()
            if batch_index == 1 or now - last_log_time >= args.log_every_seconds or processed_rows >= total_rows:
                elapsed = now - start_time
                speed = processed_rows / elapsed if elapsed > 0 else 0.0
                eta = (total_rows - processed_rows) / speed if speed > 0 else None
                log_event(
                    event="progress",
                    batch_index=batch_index,
                    processed_rows=processed_rows,
                    total_rows=total_rows,
                    progress_pct=round(processed_rows / total_rows * 100, 2),
                    speed_rows_per_sec=round(speed, 2),
                    elapsed_min=round(elapsed / 60, 2),
                    eta_min=round(eta / 60, 2) if eta is not None else None,
                )
                last_log_time = now

            if args.limit_rows and processed_rows >= args.limit_rows:
                break

    if writer is not None:
        writer.close()

    log_event(
        event="done",
        output_path=str(args.output_path),
        processed_rows=processed_rows,
        total_rows=total_rows,
        elapsed_min=round((time.time() - start_time) / 60, 2),
    )


if __name__ == "__main__":
    main()
