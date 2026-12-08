"""Preprocesa PTB-XL a arreglos .npy listos para entrenar en las 5 superclases diagnósticas."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_SAMPLING_RATE,
    SIGNAL_LENGTHS,
    SUPERCLASSES,
    TEST_FOLD,
    TRAIN_FOLDS,
    VAL_FOLD,
)
from src.dataset import read_wfdb_signal


def load_superclass_dataframe(raw_dir: Path) -> pd.DataFrame:
    """Lee metadatos de PTB-XL y construye etiquetas multi-etiqueta para las 5 superclases."""
    db_path = raw_dir / "ptbxl_database.csv"
    scp_path = raw_dir / "scp_statements.csv"
    if not db_path.exists() or not scp_path.exists():
        raise FileNotFoundError(
            f"Faltan ptbxl_database.csv o scp_statements.csv en {raw_dir}. "
            "Ejecuta primero scripts/download_ptbxl.py."
        )

    df = pd.read_csv(db_path, index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    scp_df = pd.read_csv(scp_path, index_col=0)
    diag_scp = scp_df[scp_df["diagnostic"] == 1]

    def encode_superclasses(scp_dict: dict[str, float]) -> list[float]:
        found = {
            str(diag_scp.loc[code, "diagnostic_class"])
            for code in scp_dict.keys()
            if code in diag_scp.index
        }
        return [1.0 if cls in found else 0.0 for cls in SUPERCLASSES]

    df["target"] = df["scp_codes"].apply(encode_superclasses)
    # Protocolo oficial de superclases diagnósticas: conservar registros con al menos 1 etiqueta diagnóstica
    df = df[df["target"].apply(sum) > 0].copy()
    return df


def _load_signals_array(
    df: pd.DataFrame,
    raw_dir: Path,
    filename_col: str,
    expected_len: int,
    desc: str,
) -> np.ndarray:
    """Carga señales WFDB y devuelve arreglo ``(N, 12, expected_len)`` en ``float32``."""
    n_samples = len(df)
    signals = np.zeros((n_samples, 12, expected_len), dtype=np.float32)

    for idx, rel_path in enumerate(tqdm(df[filename_col].values, desc=desc, unit="ecg")):
        sig = read_wfdb_signal(raw_dir / str(rel_path))  # (12, L)
        length = min(sig.shape[1], expected_len)
        signals[idx, :, :length] = sig[:, :length]

    return signals


def prepare_ptbxl_splits(
    raw_dir: Path,
    output_dir: Path,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
) -> dict:
    """Genera X/y en .npy para train (folds 1-8), val (fold 9) y test (fold 10) + scaler_stats."""
    if sampling_rate not in SIGNAL_LENGTHS:
        raise ValueError(f"sampling_rate debe ser uno de {list(SIGNAL_LENGTHS.keys())}")

    output_dir.mkdir(parents=True, exist_ok=True)
    filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    expected_len = SIGNAL_LENGTHS[sampling_rate]

    print(f"Leyendo metadatos desde {raw_dir}...")
    df = load_superclass_dataframe(raw_dir)

    splits = {
        "train": df[df["strat_fold"].isin(TRAIN_FOLDS)],
        "val": df[df["strat_fold"] == VAL_FOLD],
        "test": df[df["strat_fold"] == TEST_FOLD],
    }

    summary: dict = {
        "sampling_rate": sampling_rate,
        "signal_length": expected_len,
        "classes": list(SUPERCLASSES),
        "splits": {},
    }

    train_mean = None
    train_std = None

    for split_name, split_df in splits.items():
        X = _load_signals_array(
            split_df,
            raw_dir=raw_dir,
            filename_col=filename_col,
            expected_len=expected_len,
            desc=f"Cargando {split_name} ({sampling_rate} Hz)",
        )
        y = np.stack(split_df["target"].values).astype(np.float32)

        np.save(output_dir / f"X_{split_name}.npy", X)
        np.save(output_dir / f"y_{split_name}.npy", y)

        if split_name == "train":
            # Estadísticas de normalización calculadas estrictamente sobre train (folds 1-8)
            train_mean = X.mean(axis=(0, 2), keepdims=False).astype(np.float32)  # (12,)
            train_std = X.std(axis=(0, 2), keepdims=False).astype(np.float32)    # (12,)
            train_std = np.where(train_std < 1e-6, 1.0, train_std)
            np.savez(output_dir / "scaler_stats.npz", mean=train_mean, std=train_std)

        class_counts = {
            cls: int(y[:, i].sum()) for i, cls in enumerate(SUPERCLASSES)
        }
        summary["splits"][split_name] = {
            "num_samples": int(len(split_df)),
            "class_counts": class_counts,
        }

    with open(output_dir / "metadata_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nPreprocesamiento completado en: {output_dir}")
    for split_name, info in summary["splits"].items():
        print(f"  - {split_name:5s}: {info['num_samples']:5d} ECG | {info['class_counts']}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocesa PTB-XL en splits .npy para clasificación de 5 superclases."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/ptb-xl"),
        help="Directorio raíz de PTB-XL descargado.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/ptbxl_100hz"),
        help="Directorio de salida para los archivos .npy y scaler_stats.npz.",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        choices=[100, 500],
        default=DEFAULT_SAMPLING_RATE,
        help="Frecuencia de muestreo: 100 Hz (recomendado para empezar) o 500 Hz.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_ptbxl_splits(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        sampling_rate=args.sampling_rate,
    )


if __name__ == "__main__":
    main()
