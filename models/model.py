"""
Modul arsitektur Convolutional Neural Network (CNN) untuk Facial Expression Recognition.
Dirancang untuk input citra grayscale berukuran 48x48 piksel dan menghasilkan 7 kelas ekspresi.
Mendukung pengelolaan checkpoint, penyimpanan class mapping, serta pemilihan CPU/CUDA otomatis.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn

from config.settings import (
    NUM_CLASSES,
    IMAGE_CHANNELS,
    DROPOUT_RATE,
    EMOTION_CLASSES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    EMOTION_DISPLAY_NAMES,
    CLASS_MAPPING_PATH,
    BEST_MODEL_PATH,
    get_device,
)


class ConvBlock(nn.Module):
    """
    Blok Konvolusi modular yang terdiri dari:
    Conv2d -> BatchNorm2d -> ReLU -> Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d -> Dropout2d
    """

    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EmotionCNN(nn.Module):
    """
    Arsitektur CNN untuk klasifikasi 7 ekspresi wajah berdasarkan dataset FER2013.

    Spesifikasi Arsitektur:
    - Input: 1 channel (grayscale), ukuran 48 x 48.
    - Layer Konvolusi 1: 32 filter + BatchNorm + ReLU + MaxPool (48x48 -> 24x24)
    - Layer Konvolusi 2: 64 filter + BatchNorm + ReLU + MaxPool (24x24 -> 12x12)
    - Layer Konvolusi 3: 128 filter + BatchNorm + ReLU + MaxPool (12x12 -> 6x6)
    - Layer Konvolusi 4: 256 filter + BatchNorm + ReLU + AdaptiveAvgPool2d((3, 3))
    - Classifier: Flatten -> Linear(256*3*3 -> 256) -> BatchNorm1d -> ReLU -> Dropout -> Linear(256 -> num_classes)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = IMAGE_CHANNELS,
        dropout_rate: float = DROPOUT_RATE,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.dropout_rate = dropout_rate

        # Feature Extractor
        self.conv_layer1 = ConvBlock(in_channels, 32, dropout_p=0.15)
        self.conv_layer2 = ConvBlock(32, 64, dropout_p=0.20)
        self.conv_layer3 = ConvBlock(64, 128, dropout_p=0.25)

        self.conv_layer4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Dropout2d(p=0.25),
        )

        # Classifier Head (Fully Connected Layer)
        flattened_size = 256 * 3 * 3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Inisialisasi bobot Kaiming Normal untuk layer Conv2d dan Linear."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass dari tensor citra grayscale (B, 1, 48, 48) menuju logits (B, num_classes)."""
        x = self.conv_layer1(x)
        x = self.conv_layer2(x)
        x = self.conv_layer3(x)
        x = self.conv_layer4(x)
        logits = self.classifier(x)
        return logits


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Menghitung jumlah total parameter dan parameter yang dapat dilatih (trainable)."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
    }


def save_class_mapping(mapping_path: Path = CLASS_MAPPING_PATH) -> Path:
    """Menyimpan pemetaan kelas ekspresi ke dalam file JSON agar konsisten saat training & inferensi."""
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_classes": NUM_CLASSES,
        "emotion_classes": EMOTION_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
        "display_names": EMOTION_DISPLAY_NAMES,
    }
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return mapping_path


def load_class_mapping(mapping_path: Path = CLASS_MAPPING_PATH) -> Dict[str, Any]:
    """Memuat pemetaan kelas ekspresi dari file JSON. Jika belum ada, buat dari konfigurasi default."""
    if not mapping_path.exists():
        save_class_mapping(mapping_path)
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model_checkpoint(
    model: nn.Module,
    checkpoint_path: Path = BEST_MODEL_PATH,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    val_loss: float = 0.0,
    val_accuracy: float = 0.0,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Menyimpan state_dict model beserta metadata training dan class mapping ke dalam file .pth.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_class_mapping()

    checkpoint_data: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "num_classes": getattr(model, "num_classes", NUM_CLASSES),
        "in_channels": getattr(model, "in_channels", IMAGE_CHANNELS),
        "dropout_rate": getattr(model, "dropout_rate", DROPOUT_RATE),
        "epoch": epoch,
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
        "emotion_classes": EMOTION_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
    }

    if optimizer is not None:
        checkpoint_data["optimizer_state_dict"] = optimizer.state_dict()

    if extra_metadata:
        checkpoint_data["metadata"] = extra_metadata

    torch.save(checkpoint_data, checkpoint_path)
    return checkpoint_path


def load_trained_model(
    checkpoint_path: Path = BEST_MODEL_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[EmotionCNN, Dict[str, Any]]:
    """
    Memuat model CNN beserta bobot terlatih dari file checkpoint (.pth).
    Secara otomatis memetakan bobot ke CPU atau CUDA sesuai ketersediaan perangkat.

    Raises:
        FileNotFoundError: Jika file model belum tersedia.
    """
    if device is None:
        device = get_device()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {checkpoint_path}. "
            "Silakan jalankan proses training terlebih dahulu menggunakan `python -m training.train`."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        num_classes = checkpoint.get("num_classes", NUM_CLASSES)
        in_channels = checkpoint.get("in_channels", IMAGE_CHANNELS)
        dropout_rate = checkpoint.get("dropout_rate", DROPOUT_RATE)

        model = EmotionCNN(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout_rate=dropout_rate,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        metadata = {
            "epoch": checkpoint.get("epoch", 0),
            "val_loss": checkpoint.get("val_loss", None),
            "val_accuracy": checkpoint.get("val_accuracy", None),
            "emotion_classes": checkpoint.get("emotion_classes", EMOTION_CLASSES),
            "class_to_idx": checkpoint.get("class_to_idx", CLASS_TO_IDX),
            "metadata": checkpoint.get("metadata", {}),
        }
    else:
        # Fallback apabila file hanya berisi state_dict murni
        model = EmotionCNN(num_classes=NUM_CLASSES, in_channels=IMAGE_CHANNELS)
        model.load_state_dict(checkpoint)
        metadata = {
            "epoch": 0,
            "val_loss": None,
            "val_accuracy": None,
            "emotion_classes": EMOTION_CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "metadata": {},
        }

    model.to(device)
    model.eval()
    return model, metadata
