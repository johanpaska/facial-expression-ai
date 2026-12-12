"""
Sistem Training Model CNN untuk Facial Expression Recognition (FER2013).
Dapat dijalankan melalui terminal dengan perintah:
    python -m training.train

Fitur utama:
- Memeriksa kelengkapan dataset FER2013 secara otomatis.
- Menampilkan jumlah gambar dan distribusi kelas pada Train, Validation, dan Test.
- Menggunakan Adam Optimizer dan CrossEntropyLoss.
- Menghitung dan mencatat Training Loss, Validation Loss, Training Accuracy, dan Validation Accuracy.
- Menyimpan model terbaik (`best_model.pth`) berdasarkan Validation Loss terendah.
- Menyimpan checkpoint epoch terakhir (`last_checkpoint.pth`).
- Menerapkan Learning Rate Scheduler (`ReduceLROnPlateau`) dan `EarlyStopping`.
- Menyimpan riwayat training (JSON & CSV) serta grafik Loss, Accuracy, dan Distribusi Dataset.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.settings import (
    FER2013_DIR,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    VALIDATION_SPLIT,
    RANDOM_SEED,
    EARLY_STOPPING_PATIENCE,
    LR_SCHEDULER_PATIENCE,
    LR_SCHEDULER_FACTOR,
    BEST_MODEL_PATH,
    CHECKPOINT_MODEL_PATH,
    EMOTION_CLASSES,
    get_device,
)
from models.model import (
    EmotionCNN,
    count_parameters,
    save_model_checkpoint,
    save_class_mapping,
)
from training.dataset import (
    inspect_fer2013_dataset,
    create_dataloaders,
)
from training.utils import (
    set_seed,
    EarlyStopping,
    save_training_history,
    plot_training_curves,
    plot_dataset_distribution,
)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch_idx: int,
    total_epochs: int,
) -> Tuple[float, float]:
    """Menjalankan 1 epoch proses training dan mengembalikan (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch [{epoch_idx}/{total_epochs}] [TRAIN]",
        leave=False,
    )

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        _, predicted = torch.max(outputs, dim=1)
        correct += (predicted == labels).sum().item()
        total += batch_size

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{(correct / max(total, 1)) * 100:.2f}%",
        )

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch_idx: int,
    total_epochs: int,
) -> Tuple[float, float]:
    """Menjalankan 1 epoch evaluasi pada data validation dan mengembalikan (avg_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch [{epoch_idx}/{total_epochs}] [VAL]  ",
        leave=False,
    )

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        _, predicted = torch.max(outputs, dim=1)
        correct += (predicted == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def run_training(
    dataset_root: Path = FER2013_DIR,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    val_split: float = VALIDATION_SPLIT,
    patience: int = EARLY_STOPPING_PATIENCE,
    seed: int = RANDOM_SEED,
    best_model_path: Path = BEST_MODEL_PATH,
    checkpoint_path: Path = CHECKPOINT_MODEL_PATH,
) -> Dict[str, Any]:
    """
    Menjalankan pipeline training CNN secara menyeluruh dari validasi dataset hingga penyimpanan
    model terbaik berdasarkan validation loss.
    """
    set_seed(seed)
    device = get_device()

    print("=" * 70)
    print("SISTEM TRAINING CNN - FACIAL EXPRESSION RECOGNITION (FER2013)")
    print("=" * 70)
    print(f"Device Komputasi : {device} ({'CUDA GPU' if device.type == 'cuda' else 'CPU'})")
    print(f"Dataset Path     : {dataset_root}")
    print(f"Konfigurasi      : Epochs={epochs} | Batch Size={batch_size} | LR={learning_rate}")
    print("-" * 70)

    # 1. Periksa kelengkapan dataset
    inspection = inspect_fer2013_dataset(dataset_root=dataset_root, verify_images=False)
    if not inspection["is_ready"]:
        print("\n[PERINGATAN] Dataset FER2013 belum tersedia atau belum lengkap!")
        print(inspection["message"])
        if inspection["missing_folders"]:
            print(f"Folder yang belum ditemukan: {', '.join(inspection['missing_folders'])}")
        return {"status": "dataset_missing", "inspection": inspection}

    # Simpan grafik distribusi dataset
    plot_dataset_distribution(
        inspection["train_distribution"],
        inspection["test_distribution"],
    )

    # 2. Buat DataLoaders (dengan Stratified Split untuk Train & Validation)
    print("Memuat dan memvalidasi gambar dataset...")
    data_bundle = create_dataloaders(
        dataset_root=dataset_root,
        batch_size=batch_size,
        val_split=val_split,
        seed=seed,
    )

    counts = data_bundle["counts"]
    print(f"Total Gambar Training   : {counts['total_train']:,}")
    print(f"Total Gambar Validation : {counts['total_val']:,}")
    print(f"Total Gambar Testing    : {counts['total_test']:,} (Disimpan khusus untuk evaluasi akhir)")
    if data_bundle["corrupted_files"]:
        print(f"Gambar Rusak Dilewati   : {len(data_bundle['corrupted_files'])} file")

    print("\nDistribusi Kelas (Train | Validation | Test):")
    for cls_name in EMOTION_CLASSES:
        tr_c = counts["train"][cls_name]
        va_c = counts["val"][cls_name]
        te_c = counts["test"][cls_name]
        print(f"  - {cls_name.capitalize():<10}: Train={tr_c:<6} | Val={va_c:<5} | Test={te_c:<5}")
    print("-" * 70)

    # 3. Inisialisasi Model, Loss, Optimizer, dan Scheduler
    save_class_mapping()
    model = EmotionCNN().to(device)
    param_info = count_parameters(model)
    print(
        f"Arsitektur Model : EmotionCNN "
        f"(Total Parameter: {param_info['total_parameters']:,} | "
        f"Trainable: {param_info['trainable_parameters']:,})"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_SCHEDULER_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
    )
    early_stopping = EarlyStopping(patience=patience)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    # 4. Loop Training
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=data_bundle["train_loader"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            total_epochs=epochs,
        )

        val_loss, val_acc = validate_one_epoch(
            model=model,
            dataloader=data_bundle["val_loader"],
            criterion=criterion,
            device=device,
            epoch_idx=epoch,
            total_epochs=epochs,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_acc"].append(round(val_acc, 6))
        history["learning_rate"].append(current_lr)

        # Cek apakah ini model terbaik berdasarkan validation loss
        is_best = early_stopping(val_loss)
        marker = ""
        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            save_model_checkpoint(
                model=model,
                checkpoint_path=best_model_path,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_accuracy=val_acc,
                extra_metadata={
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "total_train_samples": counts["total_train"],
                    "total_val_samples": counts["total_val"],
                },
            )
            marker = " [BEST MODEL SAVED]"

        # Selalu simpan checkpoint terakhir
        save_model_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path,
            optimizer=optimizer,
            epoch=epoch,
            val_loss=val_loss,
            val_accuracy=val_acc,
        )

        # Simpan riwayat dan grafik secara berkala setiap selesai 1 epoch
        save_training_history(history)
        plot_training_curves(history)

        elapsed = time.time() - epoch_start
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
            f"LR: {current_lr:.6f}{marker}"
        )

        if early_stopping.early_stop:
            print(
                f"\n[EARLY STOPPING] Validation loss tidak membaik selama {patience} epoch berturut-turut. "
                f"Menghentikan training pada epoch {epoch}."
            )
            break

    total_duration = time.time() - start_time
    print("=" * 70)
    print("TRAINING SELESAI!")
    print(f"Total Waktu Training    : {total_duration / 60:.2f} menit")
    print(f"Epoch Terbaik           : {best_epoch}")
    print(f"Best Validation Loss    : {best_val_loss:.4f}")
    print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"Lokasi Model Terbaik    : {best_model_path}")
    print("=" * 70)

    return {
        "status": "completed",
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_acc,
        "best_model_path": str(best_model_path),
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training Convolutional Neural Network (CNN) pada dataset FER2013."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(FER2013_DIR),
        help="Path menuju direktori dataset FER2013 (default: data/fer2013)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Jumlah epoch training (default: {EPOCHS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Ukuran batch training (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate awal Adam optimizer (default: {LEARNING_RATE})",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help=f"Patience untuk early stopping (default: {EARLY_STOPPING_PATIENCE})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_training(
        dataset_root=Path(args.data_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
    )
    if result.get("status") != "completed":
        sys.exit(1)
