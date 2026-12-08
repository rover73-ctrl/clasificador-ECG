"""Dataset de PyTorch y aumentos fisiológicamente válidos para señales ECG de PTB-XL."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def read_wfdb_signal(record_path: str | Path) -> np.ndarray:
    """Lee un registro WFDB y retorna su señal física de forma ``(num_leads, L)`` en ``float32``."""
    import wfdb

    path_str = str(record_path)
    if hasattr(wfdb, "read_record"):
        record = wfdb.read_record(path_str, layout="uniform")
        raw = record.signals.values
    else:
        record = wfdb.rdrecord(path_str)
        raw = record.p_signal
    return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).T.astype(np.float32)


class ECGAugment:
    """Aumentos de datos seguros para ECG (sin inversión temporal ni alteración de polaridad)."""

    def __init__(
        self,
        crop_length: Optional[int] = None,
        scale_range: tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.02,
        baseline_amp: float = 0.05,
        p_noise: float = 0.5,
        p_scale: float = 0.5,
        p_baseline: float = 0.3,
    ) -> None:
        self.crop_length = crop_length
        self.scale_range = scale_range
        self.noise_std = noise_std
        self.baseline_amp = baseline_amp
        self.p_noise = p_noise
        self.p_scale = p_scale
        self.p_baseline = p_baseline

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Aplica aumentos a un ECG de forma ``(12, L)``."""
        x = x.copy()
        num_leads, length = x.shape

        if self.crop_length is not None and self.crop_length < length:
            start = np.random.randint(0, length - self.crop_length + 1)
            x = x[:, start : start + self.crop_length]
            length = self.crop_length

        if np.random.rand() < self.p_scale:
            scale = np.random.uniform(self.scale_range[0], self.scale_range[1], size=(num_leads, 1))
            x = x * scale.astype(np.float32)

        if np.random.rand() < self.p_noise:
            noise = np.random.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
            x = x + noise

        if np.random.rand() < self.p_baseline:
            # Simula deriva respiratoria de baja frecuencia (0.15 - 0.5 Hz aprox.)
            t = np.linspace(0.0, 1.0, length, dtype=np.float32)
            freq = np.random.uniform(0.5, 2.5)
            phase = np.random.uniform(0.0, 2.0 * np.pi)
            amp = np.random.uniform(0.0, self.baseline_amp, size=(num_leads, 1)).astype(np.float32)
            wander = amp * np.sin(2.0 * np.pi * freq * t + phase)[None, :]
            x = x + wander

        return x


def extract_eval_crops(signal: np.ndarray, crop_length: Optional[int], num_crops: int = 4) -> np.ndarray:
    """Extrae ventanas uniformemente espaciadas de ``(12, L)`` para inferencia multi-ventana."""
    _, length = signal.shape
    if crop_length is None or crop_length >= length:
        return signal[None, :, :]

    if num_crops <= 1:
        start = (length - crop_length) // 2
        return signal[None, :, start : start + crop_length]

    starts = np.linspace(0, length - crop_length, num=num_crops, dtype=int)
    crops = [signal[:, s : s + crop_length] for s in starts]
    return np.stack(crops, axis=0)


class PTBXLNumpyDataset(Dataset):
    """Dataset rápido respaldado por arreglos ``.npy`` preprocesados de PTB-XL."""

    def __init__(
        self,
        x_path: str | Path,
        y_path: str | Path,
        mean: np.ndarray,
        std: np.ndarray,
        augment: Optional[ECGAugment] = None,
        crop_length: Optional[int] = None,
        mmap: bool = True,
    ) -> None:
        self.X = np.load(x_path, mmap_mode="r" if mmap else None)
        self.y = np.load(y_path).astype(np.float32)
        self.mean = mean.astype(np.float32).reshape(-1, 1)
        self.std = std.astype(np.float32).reshape(-1, 1)
        self.augment = augment
        self.crop_length = crop_length

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.array(self.X[idx], dtype=np.float32, copy=True)
        # Estandarización por derivación con estadísticas del conjunto de entrenamiento
        x = (x - self.mean) / (self.std + 1e-6)

        if self.augment is not None:
            x = self.augment(x)
        elif self.crop_length is not None and self.crop_length < x.shape[-1]:
            start = (x.shape[-1] - self.crop_length) // 2
            x = x[:, start : start + self.crop_length]

        y = self.y[idx]
        return torch.from_numpy(x), torch.from_numpy(y)
