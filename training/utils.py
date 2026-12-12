"""
Modul utilitas untuk proses training dan evaluasi model CNN:
- Pengaturan random seed agar eksperimen reproducible.
- EarlyStopping untuk menghentikan training saat validation loss tidak lagi membaik.
- Penyimpanan riwayat training (JSON & CSV).
- Pembuatan grafik kurva Loss, kurva Accuracy, Confusion Matrix, dan distribusi dataset.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib

# Gunakan backend non-interaktif Agg agar aman dijalankan lewat terminal maupun Streamlit
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config.settings import (
    EMOTION_CLASSES,
    EMOTION_COLORS_HEX,
    TRAINING_HISTORY_JSON,
    TRAINING_HISTORY_CSV,
    LOSS_GRAPH_PATH,
    ACCURACY_GRAPH_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_DISTRIBUTION_PATH,
    RANDOM_SEED,
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Mengatur random seed pada Python, NumPy, dan PyTorch agar hasil training konsisten."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """
    Memantau validation loss dan menghentikan proses training lebih awal apabila
    validation loss tidak membaik setelah sejumlah epoch (`patience`).
    """

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Memeriksa apakah `val_loss` merupakan nilai terbaik sejauh ini.
        Mengembalikan `True` jika merupakan rekor terbaik baru (`is_best`), `False` jika tidak.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            return True

        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


def save_training_history(
    history: Dict[str, List[float]],
    json_path: Path = TRAINING_HISTORY_JSON,
    csv_path: Path = TRAINING_HISTORY_CSV,
) -> None:
    """Menyimpan riwayat metrik training per epoch ke file JSON dan CSV."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    df = pd.DataFrame(history)
    df.to_csv(csv_path, index=False)


def load_training_history(json_path: Path = TRAINING_HISTORY_JSON) -> Optional[Dict[str, Any]]:
    """Memuat riwayat training dari file JSON jika tersedia."""
    if not json_path.exists():
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(
    history: Dict[str, List[float]],
    loss_output_path: Path = LOSS_GRAPH_PATH,
    acc_output_path: Path = ACCURACY_GRAPH_PATH,
) -> Tuple[Path, Path]:
    """
    Membuat dan menyimpan grafik:
    1. Training Loss vs Validation Loss
    2. Training Accuracy vs Validation Accuracy
    """
    loss_output_path.parent.mkdir(parents=True, exist_ok=True)
    acc_output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.get("train_loss", [])) + 1)

    # 1. Grafik Loss
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    ax.plot(epochs, history["train_loss"], label="Training Loss", color="#2563EB", linewidth=2, marker="o", markersize=4)
    ax.plot(epochs, history["val_loss"], label="Validation Loss", color="#DC2626", linewidth=2, marker="s", markersize=4)
    ax.set_title("Grafik Training vs Validation Loss", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(loss_output_path)
    plt.close(fig)

    # 2. Grafik Accuracy
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    train_acc_pct = [a * 100.0 if a <= 1.0 else a for a in history["train_acc"]]
    val_acc_pct = [a * 100.0 if a <= 1.0 else a for a in history["val_acc"]]
    ax.plot(epochs, train_acc_pct, label="Training Accuracy (%)", color="#059669", linewidth=2, marker="o", markersize=4)
    ax.plot(epochs, val_acc_pct, label="Validation Accuracy (%)", color="#D97706", linewidth=2, marker="s", markersize=4)
    ax.set_title("Grafik Training vs Validation Accuracy", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(acc_output_path)
    plt.close(fig)

    return loss_output_path, acc_output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = EMOTION_CLASSES,
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Membuat visualisasi Confusion Matrix pada data testing dan menyimpannya ke file PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=120)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in class_names],
        yticklabels=[c.capitalize() for c in class_names],
        cbar=True,
        ax=ax,
    )
    ax.set_title("Confusion Matrix Evaluasi Data Testing (FER2013)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Prediksi Model (Predicted Label)", fontsize=11)
    ax.set_ylabel("Label Sebenarnya (True Label)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_dataset_distribution(
    train_dist: Dict[str, int],
    test_dist: Dict[str, int],
    output_path: Path = DATASET_DISTRIBUTION_PATH,
) -> Path:
    """Membuat visualisasi distribusi jumlah gambar per kategori pada Train dan Test set."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    classes = [c.capitalize() for c in EMOTION_CLASSES]
    train_vals = [train_dist.get(c, 0) for c in EMOTION_CLASSES]
    test_vals = [test_dist.get(c, 0) for c in EMOTION_CLASSES]

    x = np.arange(len(classes))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
    rects1 = ax.bar(x - width / 2, train_vals, width, label="Train Set", color="#3B82F6")
    rects2 = ax.bar(x + width / 2, test_vals, width, label="Test Set", color="#10B981")

    ax.set_title("Distribusi Gambar Dataset FER2013 per Kategori Ekspresi", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Kategori Ekspresi", fontsize=11)
    ax.set_ylabel("Jumlah Gambar", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    for rect in rects1:
        h = rect.get_height()
        if h > 0:
            ax.annotate(
                f"{h}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    for rect in rects2:
        h = rect.get_height()
        if h > 0:
            ax.annotate(
                f"{h}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
