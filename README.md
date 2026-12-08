# Clasificador de Anomalías Cardíacas en PTB-XL (5 Superclases Diagnósticas)

Proyecto en **PyTorch** para clasificación multi-etiqueta de electrocardiogramas (ECG) de **12 derivaciones** usando el benchmark oficial de **PTB-XL** en sus 5 superclases diagnósticas:

| Superclase | Significado |
| :--- | :--- |
| `NORM` | ECG normal |
| `MI` | Infarto de miocardio |
| `STTC` | Cambios del segmento ST/T |
| `CD` | Alteración de la conducción |
| `HYP` | Hipertrofia |

## Características principales
* **Arquitectura**: `SE-ResNet1D` (ResNet 1D con bloques Squeeze-and-Excitation y pooling combinado `AvgPool + MaxPool`) diseñada para entradas `(batch, 12, L)`.
* **Split oficial sin fuga de pacientes**: usa `strat_fold` `1–8` (entrenamiento), `9` (validación y calibración de umbrales) y `10` (test oficial).
* **Normalización estricta**: media y desviación estándar por derivación calculadas **solo** sobre los folds `1–8`.
* **Aumentos seguros para ECG**: recorte temporal opcional, escalado de amplitud, ruido gaussiano y deriva respiratoria de baja frecuencia (sin inversión temporal).
* **Evaluación completa**: `Macro AUROC`, `Macro AUPRC`, `Macro F1`, métricas por clase (sensibilidad, especificidad, F1) y `AUROC` derivada de detección binaria de anomalías.

## Estructura del proyecto
```text
ptbxl_classifier/
├── requirements.txt
├── src/
│   ├── config.py        # Constantes de PTB-XL y folds oficiales
│   ├── model.py         # SE-ResNet1D para 12 derivaciones
│   ├── dataset.py       # Dataset .npy con mmap + aumentos ECG
│   └── metrics.py       # AUROC, AUPRC, F1 y calibración de umbrales
├── scripts/
│   ├── download_ptbxl.py # Descarga oficial desde PhysioNet (v1.0.3)
│   ├── prepare_data.py   # Convierte registros WFDB a .npy + scaler_stats.npz
│   ├── train.py          # Entrenamiento (AdamW, CosineAnnealing, AMP, Early Stopping)
│   ├── evaluate.py       # Evaluación oficial en Fold 10
│   └── predict.py        # Inferencia sobre un ECG WFDB o .npy
└── tests/
    └── test_pipeline.py  # Pruebas unitarias y smoke test de punta a punta
```

## Uso paso a paso

### 1. Instalar dependencias
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Descargar PTB-XL (~1.8 GB desde PhysioNet)
```bash
python scripts/download_ptbxl.py --output-dir data/raw/ptb-xl
```

### 3. Preprocesar a `.npy` (100 Hz recomendado para empezar)
```bash
python scripts/prepare_data.py \
  --raw-dir data/raw/ptb-xl \
  --output-dir data/processed/ptbxl_100hz \
  --sampling-rate 100
```
*(Usa `--sampling-rate 500` si prefieres entrenar con las señales de 500 Hz).*

### 4. Entrenar el modelo
```bash
python scripts/train.py \
  --data-dir data/processed/ptbxl_100hz \
  --output-dir checkpoints/resnet1d_100hz \
  --epochs 35 \
  --batch-size 64 \
  --lr 1e-3
```
Consejo para mejorar aún más la generalización (entrenamiento con ventanas de 5 segundos y promedio multi-ventana en evaluación):
```bash
python scripts/train.py \
  --data-dir data/processed/ptbxl_100hz \
  --output-dir checkpoints/resnet1d_100hz_crop500 \
  --crop-length 500 \
  --epochs 40
```

### 5. Evaluar en el conjunto oficial de Test (Fold 10)
```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/resnet1d_100hz/best_model.pt \
  --data-dir data/processed/ptbxl_100hz
```

### 6. Predecir un ECG individual
```bash
python scripts/predict.py \
  --checkpoint checkpoints/resnet1d_100hz/best_model.pt \
  --input data/raw/ptb-xl/records100/00000/00001_lr
```

## Pruebas automáticas
Verifica que todo el pipeline funcione correctamente sin descargar el dataset:
```bash
python -m unittest discover -s tests -v
```

> **Aviso:** Este proyecto tiene fines educativos y de investigación. No sustituye el criterio médico ni cuenta con validación clínica para uso diagnóstico real.
