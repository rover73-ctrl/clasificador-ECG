"""Inferencia de un registro ECG individual (archivo WFDB o .npy) con el modelo PTB-XL."""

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

from scripts.train import resolve_device
from src.config import NUM_LEADS, SUPERCLASSES, SUPERCLASS_DESCRIPTIONS
from src.dataset import extract_eval_crops, read_wfdb_signal
from src.model import ResNet1D


def load_ecg_signal(input_path: Path) -> np.ndarray:
    """Carga un ECG de 12 derivaciones desde ``.npy`` o registro WFDB y retorna forma ``(12, L)``."""
    if input_path.suffix == ".npy":
        sig = np.load(input_path).astype(np.float32)
        if sig.ndim != 2:
            raise ValueError(f"Se esperaba un arreglo 2D, pero se recibió forma {sig.shape}.")
        if sig.shape[0] == NUM_LEADS:
            return sig
        if sig.shape[1] == NUM_LEADS:
            return sig.T
        raise ValueError(
            f"El arreglo debe tener 12 derivaciones en un eje (recibido: {sig.shape})."
        )

    # Registro WFDB: aceptar con o sin extensión .hea / .dat
    record_base = input_path.with_suffix("") if input_path.suffix in {".hea", ".dat"} else input_path
    sig = read_wfdb_signal(record_base)
    if sig.shape[0] != NUM_LEADS:
        raise ValueError(f"Se esperaban {NUM_LEADS} derivaciones, pero WFDB devolvió {sig.shape[0]}.")
    return sig


@torch.no_grad()
def predict_single(
    checkpoint_path: Path,
    input_path: Path,
    device_arg: str = "auto",
) -> dict:
    device = resolve_device(device_arg)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = ResNet1D(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32).reshape(-1, 1)
    std = np.asarray(ckpt["scaler_std"], dtype=np.float32).reshape(-1, 1)
    classes = list(ckpt.get("classes", SUPERCLASSES))
    thresholds = ckpt.get("thresholds", {c: 0.5 for c in classes})
    crop_length = ckpt.get("crop_length", None)
    num_eval_crops = ckpt.get("num_eval_crops", 4)

    signal = load_ecg_signal(input_path)
    signal = (signal - mean) / (std + 1e-6)
    crops = extract_eval_crops(signal, crop_length=crop_length, num_crops=num_eval_crops)

    tensor = torch.from_numpy(crops).to(device)
    probs = torch.sigmoid(model(tensor)).mean(dim=0).cpu().numpy()

    predictions = {}
    detected = []
    for cls, prob in zip(classes, probs):
        th = float(thresholds.get(cls, 0.5))
        is_pos = bool(prob >= th)
        predictions[cls] = {
            "description": SUPERCLASS_DESCRIPTIONS.get(cls, cls),
            "probability": round(float(prob), 4),
            "threshold": round(th, 4),
            "detected": is_pos,
        }
        if is_pos:
            detected.append(cls)

    pathological_detected = [c for c in detected if c != "NORM"]
    status = "ANOMALÍA DETECTADA" if pathological_detected else "NORMAL"

    return {
        "input": str(input_path),
        "status": status,
        "detected_superclasses": detected,
        "predictions": predictions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predice las 5 superclases de PTB-XL para un ECG individual."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/resnet1d_100hz/best_model.pt"),
        help="Ruta al modelo entrenado (best_model.pt).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Ruta a un registro WFDB (ej. data/raw/ptb-xl/records100/00000/00001_lr) o un archivo .npy.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--json", action="store_true", help="Imprimir salida en formato JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_single(args.checkpoint, args.input, device_arg=args.device)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"\nArchivo : {result['input']}")
    print(f"Estado  : {result['status']}")
    print(f"Clases  : {', '.join(result['detected_superclasses']) or 'Ninguna sobre umbral'}\n")
    print(f"{'Clase':<7} {'Prob.':>7} {'Umbral':>7} {'Detectada':>10}  Descripción")
    print("-" * 64)
    for cls, info in result["predictions"].items():
        flag = "SÍ" if info["detected"] else "no"
        print(
            f"{cls:<7} {info['probability']:>7.4f} {info['threshold']:>7.4f} "
            f"{flag:>10}  {info['description']}"
        )


if __name__ == "__main__":
    main()
