"""Configuración y constantes del benchmark PTB-XL (5 superclases diagnósticas)."""

from __future__ import annotations

SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")

SUPERCLASS_DESCRIPTIONS: dict[str, str] = {
    "NORM": "ECG normal",
    "MI": "Infarto de miocardio",
    "STTC": "Cambios del segmento ST/T",
    "CD": "Alteración de la conducción",
    "HYP": "Hipertrofia",
}

NUM_CLASSES: int = len(SUPERCLASSES)
NUM_LEADS: int = 12

DEFAULT_SAMPLING_RATE: int = 100
SIGNAL_LENGTHS: dict[int, int] = {
    100: 1000,  # 10 segundos a 100 Hz
    500: 5000,  # 10 segundos a 500 Hz
}

# División oficial estratificada por paciente de PTB-XL (Wagner et al., 2020)
TRAIN_FOLDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
VAL_FOLD: int = 9
TEST_FOLD: int = 10
