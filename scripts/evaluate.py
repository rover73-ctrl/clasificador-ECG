"""Evaluación oficial en el conjunto de test de PTB-XL (Fold 10)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import predict_split, resolve_device
from src.config import SUPERCLASSES
from src.metrics import compute_multilabel_metrics, format_metrics_table
from src.model import ResNet1D


def evaluate(
    checkpoint_path: Path,
    data_dir: Path,
    output_json: Path | None = None,
    batch_size: int = 128,
    device_arg: str = "auto",
) -> dict:
    device = resolve_device(device_arg)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = ResNet1D(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    std = np.asarray(ckpt["scaler_std"], dtype=np.float32)
    thresholds = ckpt.get("thresholds", {c: 0.5 for c in SUPERCLASSES})
    crop_length = ckpt.get("crop_length", None)
    num_eval_crops = ckpt.get("num_eval_crops", 4)

    y_test = np.load(data_dir / "y_test.npy").astype(np.float32)
    test_probs = predict_split(
        model=model,
        x_path=data_dir / "X_test.npy",
        mean=mean,
        std=std,
        device=device,
        batch_size=batch_size,
        crop_length=crop_length,
        num_eval_crops=num_eval_crops,
    )

    metrics = compute_multilabel_metrics(y_test, test_probs, thresholds=thresholds)
    print("\n=== Resultados Oficiales en Test (Fold 10) ===")
    print(format_metrics_table(metrics))

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\nMétricas guardadas en: {output_json}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalúa un modelo entrenado en el Fold 10 de PTB-XL.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/resnet1d_100hz/best_model.pt"),
        help="Ruta al checkpoint best_model.pt.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/ptbxl_100hz"),
        help="Directorio con X_test.npy e y_test.npy.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("checkpoints/resnet1d_100hz/test_metrics.json"),
        help="Archivo JSON donde guardar el reporte de test.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_json=args.output_json,
        batch_size=args.batch_size,
        device_arg=args.device,
    )


if __name__ == "__main__":
    main()
