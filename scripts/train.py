"""Entrenamiento de ResNet-1D multi-etiqueta sobre las 5 superclases de PTB-XL."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NUM_CLASSES, NUM_LEADS, SUPERCLASSES
from src.dataset import ECGAugment, PTBXLNumpyDataset, extract_eval_crops
from src.metrics import (
    compute_multilabel_metrics,
    find_optimal_thresholds,
    format_metrics_table,
)
from src.model import ResNet1D


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_split(
    model: nn.Module,
    x_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    crop_length: int | None = None,
    num_eval_crops: int = 4,
) -> np.ndarray:
    """Genera probabilidades para un split completo (promediando ventanas si crop_length < L)."""
    model.eval()
    X = np.load(x_path, mmap_mode="r")
    mean_col = mean.astype(np.float32).reshape(-1, 1)
    std_col = std.astype(np.float32).reshape(-1, 1)

    n_samples = X.shape[0]
    all_probs = []

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_np = np.array(X[start:end], dtype=np.float32, copy=True)
        batch_np = (batch_np - mean_col[None, :, :]) / (std_col[None, :, :] + 1e-6)

        if crop_length is not None and crop_length < batch_np.shape[-1]:
            # Multi-crop TTA: promedia probabilidades de múltiples ventanas temporales
            crop_batches = [
                extract_eval_crops(sample, crop_length=crop_length, num_crops=num_eval_crops)
                for sample in batch_np
            ]
            # (B, K, 12, crop_len) -> (B * K, 12, crop_len)
            stacked = np.stack(crop_batches, axis=0)
            b, k, c, l = stacked.shape
            tensor = torch.from_numpy(stacked.reshape(b * k, c, l)).to(device)
            logits = model(tensor)
            probs = torch.sigmoid(logits).view(b, k, -1).mean(dim=1)
        else:
            tensor = torch.from_numpy(batch_np).to(device)
            logits = model(tensor)
            probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0)


def compute_pos_weight(y_train: np.ndarray, max_weight: float = 10.0) -> torch.Tensor:
    """Calcula pesos por clase (negativos / positivos) para compensar desbalanceo."""
    pos = np.clip(y_train.sum(axis=0), a_min=1.0, a_max=None)
    neg = np.clip(len(y_train) - pos, a_min=1.0, a_max=None)
    weights = np.clip(neg / pos, a_min=1.0, a_max=max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def train(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stats = np.load(args.data_dir / "scaler_stats.npz")
    mean, std = stats["mean"], stats["std"]

    augment = None
    if not args.no_augment:
        augment = ECGAugment(crop_length=args.crop_length)

    train_ds = PTBXLNumpyDataset(
        x_path=args.data_dir / "X_train.npy",
        y_path=args.data_dir / "y_train.npy",
        mean=mean,
        std=std,
        augment=augment,
        crop_length=args.crop_length,
    )
    y_val = np.load(args.data_dir / "y_val.npy").astype(np.float32)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = ResNet1D(
        in_channels=NUM_LEADS,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        dropout=args.dropout,
        head_dropout=args.head_dropout,
        use_se=not args.no_se,
    ).to(device)

    pos_weight = compute_pos_weight(train_ds.y).to(device) if args.use_pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
        eta_min=args.lr * 0.01,
    )

    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Dispositivo: {device} | Muestras train: {len(train_ds)} | Muestras val: {len(y_val)}")
    if pos_weight is not None:
        print(f"pos_weight por clase ({SUPERCLASSES}): {np.round(pos_weight.cpu().numpy(), 2)}")

    best_val_auroc = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []
    best_ckpt_path = args.output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total_seen = 0

        pbar = tqdm(train_loader, desc=f"Época {epoch:02d}/{args.epochs:02d}", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            batch_n = xb.size(0)
            running_loss += float(loss.item()) * batch_n
            total_seen += batch_n
            pbar.set_postfix(loss=f"{running_loss / total_seen:.4f}")

        scheduler.step()
        train_loss = running_loss / max(total_seen, 1)

        val_probs = predict_split(
            model=model,
            x_path=args.data_dir / "X_val.npy",
            mean=mean,
            std=std,
            device=device,
            batch_size=args.batch_size * 2,
            crop_length=args.crop_length,
            num_eval_crops=args.num_eval_crops,
        )
        val_metrics = compute_multilabel_metrics(y_val, val_probs)
        val_auroc = val_metrics["macro_auroc"]
        val_auprc = val_metrics["macro_auprc"]
        lr_now = optimizer.param_groups[0]["lr"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_auroc": val_auroc,
            "val_macro_auprc": val_auprc,
            "val_macro_f1_at_05": val_metrics["macro_f1"],
            "lr": lr_now,
        }
        history.append(epoch_record)

        print(
            f"Época {epoch:02d}/{args.epochs:02d} | "
            f"loss: {train_loss:.4f} | "
            f"val macro-AUROC: {val_auroc:.4f} | "
            f"val macro-AUPRC: {val_auprc:.4f} | "
            f"lr: {lr_now:.2e}"
        )

        # En datasets sintéticos muy pequeños val_auroc podría ser NaN; guardamos al menos la 1.ª época
        improved = (np.isnan(val_auroc) and best_val_auroc < 0) or (
            not np.isnan(val_auroc) and val_auroc > best_val_auroc
        )
        if improved:
            best_val_auroc = float(val_auroc) if not np.isnan(val_auroc) else 0.0
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "classes": list(SUPERCLASSES),
                    "scaler_mean": mean,
                    "scaler_std": std,
                    "crop_length": args.crop_length,
                    "num_eval_crops": args.num_eval_crops,
                    "best_val_macro_auroc": best_val_auroc,
                    "epoch": epoch,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(f"Early stopping activado tras {args.patience} épocas sin mejora.")
                break

    # Calibración de umbrales óptimos por clase usando el mejor modelo sobre validación (fold 9)
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_val_probs = predict_split(
        model=model,
        x_path=args.data_dir / "X_val.npy",
        mean=mean,
        std=std,
        device=device,
        batch_size=args.batch_size * 2,
        crop_length=args.crop_length,
        num_eval_crops=args.num_eval_crops,
    )
    optimal_thresholds = find_optimal_thresholds(y_val, best_val_probs)
    final_val_metrics = compute_multilabel_metrics(y_val, best_val_probs, thresholds=optimal_thresholds)

    ckpt["thresholds"] = optimal_thresholds
    torch.save(ckpt, best_ckpt_path)

    with open(args.output_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(optimal_thresholds, f, indent=2)
    with open(args.output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(args.output_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_val_metrics, f, indent=2)

    print("\n=== Resumen en Validación (Fold 9) con umbrales optimizados ===")
    print(format_metrics_table(final_val_metrics))
    print(f"\nMejor modelo guardado en: {best_ckpt_path}")
    return best_ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena ResNet-1D para clasificar las 5 superclases de PTB-XL."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/ptbxl_100hz"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/resnet1d_100hz"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--head-dropout", type=float, default=0.3)
    parser.add_argument(
        "--crop-length",
        type=int,
        default=None,
        help="Longitud de recorte aleatorio en muestras (ej. 500 para 5s a 100Hz; None = señal completa).",
    )
    parser.add_argument("--num-eval-crops", type=int, default=4)
    parser.add_argument("--use-pos-weight", action="store_true", help="Aplica pesos por desbalanceo en BCE.")
    parser.add_argument("--no-augment", action="store_true", help="Desactiva data augmentation.")
    parser.add_argument("--no-se", action="store_true", help="Desactiva bloques Squeeze-and-Excitation.")
    parser.add_argument("--no-amp", action="store_true", help="Desactiva precisión mixta en CUDA.")
    parser.add_argument("--patience", type=int, default=10, help="Épocas sin mejora para early stopping.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
