"""Pruebas unitarias y smoke test de punta a punta con ECG sintéticos (12 derivaciones)."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import evaluate
from scripts.predict import predict_single
from scripts.prepare_data import prepare_ptbxl_splits
from scripts.train import train
from src.config import NUM_CLASSES, NUM_LEADS, SUPERCLASSES
from src.dataset import ECGAugment, PTBXLNumpyDataset, extract_eval_crops
from src.metrics import compute_multilabel_metrics, find_optimal_thresholds
from src.model import ResNet1D


def _make_synthetic_split(n_samples: int, length: int, rng: np.random.Generator):
    X = rng.normal(0.0, 1.0, size=(n_samples, NUM_LEADS, length)).astype(np.float32)
    y = np.zeros((n_samples, NUM_CLASSES), dtype=np.float32)
    for i in range(n_samples):
        cls = i % NUM_CLASSES
        y[i, cls] = 1.0
        # Señal diferenciable simple por clase para que el pipeline tenga variabilidad real
        X[i, cls % NUM_LEADS, :] += 1.5
    return X, y


class TestPTBXLPipeline(unittest.TestCase):
    def test_resnet1d_forward_shape(self) -> None:
        model = ResNet1D(in_channels=NUM_LEADS, num_classes=NUM_CLASSES, base_channels=16)
        x = torch.randn(4, NUM_LEADS, 1000)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (4, NUM_CLASSES))

    def test_augment_and_eval_crops(self) -> None:
        sig = np.random.randn(NUM_LEADS, 1000).astype(np.float32)
        aug = ECGAugment(crop_length=500)
        out = aug(sig)
        self.assertEqual(out.shape, (NUM_LEADS, 500))

        crops = extract_eval_crops(sig, crop_length=500, num_crops=4)
        self.assertEqual(crops.shape, (4, NUM_LEADS, 500))

    def test_metrics_and_thresholds(self) -> None:
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=(50, NUM_CLASSES)).astype(np.float32)
        # Asegurar al menos un 0 y un 1 por clase
        y_true[0, :] = 0.0
        y_true[1, :] = 1.0
        y_prob = np.clip(y_true * 0.7 + rng.uniform(0.0, 0.3, size=y_true.shape), 0.0, 1.0)

        thresholds = find_optimal_thresholds(y_true, y_prob)
        self.assertEqual(set(thresholds.keys()), set(SUPERCLASSES))

        metrics = compute_multilabel_metrics(y_true, y_prob, thresholds=thresholds)
        self.assertGreater(metrics["macro_auroc"], 0.8)
        self.assertGreater(metrics["macro_f1"], 0.7)

    def test_prepare_ptbxl_splits(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            out_dir = Path(tmp) / "processed"
            rec_dir = raw_dir / "records100" / "00000"
            rec_dir.mkdir(parents=True)

            # Crear scp_statements.csv mínimo con códigos diagnósticos y uno no diagnóstico
            scp_df = pd.DataFrame(
                {
                    "diagnostic": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                    "diagnostic_class": ["NORM", "MI", "STTC", "CD", "HYP", np.nan],
                },
                index=["NORM", "IMI", "NDT", "LAFB", "LVH", "SR"],
            )
            scp_df.to_csv(raw_dir / "scp_statements.csv")

            records = [
                (1, "{'NORM': 100.0, 'SR': 0.0}", 1),
                (2, "{'IMI': 100.0, 'NDT': 50.0}", 2),
                (3, "{'LAFB': 100.0}", 9),
                (4, "{'LVH': 100.0}", 10),
                (5, "{'SR': 0.0}", 3),  # sin superclase diagnóstica -> debe filtrarse
            ]
            rows = []
            for ecg_id, scp_str, fold in records:
                name = f"{ecg_id:05d}_lr"
                sig = rng.normal(0.0, 0.5, size=(1000, NUM_LEADS)).astype(np.float64)
                wfdb.wrsamp(
                    record_name=name,
                    fs=100,
                    units=["mV"] * NUM_LEADS,
                    sig_name=[f"L{i}" for i in range(NUM_LEADS)],
                    p_signal=sig,
                    write_dir=str(rec_dir),
                )
                rows.append(
                    {
                        "ecg_id": ecg_id,
                        "scp_codes": scp_str,
                        "strat_fold": fold,
                        "filename_lr": f"records100/00000/{name}",
                    }
                )
            pd.DataFrame(rows).to_csv(raw_dir / "ptbxl_database.csv", index=False)

            summary = prepare_ptbxl_splits(raw_dir=raw_dir, output_dir=out_dir, sampling_rate=100)
            self.assertEqual(summary["splits"]["train"]["num_samples"], 2)
            self.assertEqual(summary["splits"]["val"]["num_samples"], 1)
            self.assertEqual(summary["splits"]["test"]["num_samples"], 1)

            X_train = np.load(out_dir / "X_train.npy")
            y_train = np.load(out_dir / "y_train.npy")
            self.assertEqual(X_train.shape, (2, NUM_LEADS, 1000))
            # Registro 2 tiene MI + STTC (multi-etiqueta)
            self.assertEqual(y_train[1].tolist(), [0.0, 1.0, 1.0, 0.0, 0.0])

    def test_end_to_end_train_evaluate_predict(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "processed"
            ckpt_dir = tmp_path / "ckpt"
            data_dir.mkdir(parents=True)

            X_train, y_train = _make_synthetic_split(30, 1000, rng)
            X_val, y_val = _make_synthetic_split(15, 1000, rng)
            X_test, y_test = _make_synthetic_split(15, 1000, rng)

            np.save(data_dir / "X_train.npy", X_train)
            np.save(data_dir / "y_train.npy", y_train)
            np.save(data_dir / "X_val.npy", X_val)
            np.save(data_dir / "y_val.npy", y_val)
            np.save(data_dir / "X_test.npy", X_test)
            np.save(data_dir / "y_test.npy", y_test)

            mean = X_train.mean(axis=(0, 2)).astype(np.float32)
            std = X_train.std(axis=(0, 2)).astype(np.float32)
            np.savez(data_dir / "scaler_stats.npz", mean=mean, std=std)

            ds = PTBXLNumpyDataset(data_dir / "X_train.npy", data_dir / "y_train.npy", mean, std, mmap=False)
            sample_x, sample_y = ds[0]
            self.assertEqual(tuple(sample_x.shape), (NUM_LEADS, 1000))
            self.assertEqual(tuple(sample_y.shape), (NUM_CLASSES,))

            train_args = argparse.Namespace(
                data_dir=data_dir,
                output_dir=ckpt_dir,
                epochs=2,
                batch_size=10,
                lr=1e-3,
                weight_decay=1e-2,
                base_channels=16,
                dropout=0.1,
                head_dropout=0.1,
                crop_length=500,
                num_eval_crops=2,
                use_pos_weight=True,
                no_augment=False,
                no_se=False,
                no_amp=True,
                patience=5,
                num_workers=0,
                seed=42,
                device="cpu",
            )
            ckpt_path = train(train_args)
            self.assertTrue(ckpt_path.exists())

            test_json = ckpt_dir / "test_metrics.json"
            metrics = evaluate(
                checkpoint_path=ckpt_path,
                data_dir=data_dir,
                output_json=test_json,
                batch_size=8,
                device_arg="cpu",
            )
            self.assertTrue(test_json.exists())
            self.assertIn("macro_auroc", metrics)

            sample_npy = tmp_path / "sample_ecg.npy"
            np.save(sample_npy, X_test[0])
            pred = predict_single(ckpt_path, sample_npy, device_arg="cpu")
            self.assertIn(pred["status"], {"NORMAL", "ANOMALÍA DETECTADA"})
            self.assertEqual(set(pred["predictions"].keys()), set(SUPERCLASSES))


if __name__ == "__main__":
    unittest.main()
