"""
Unit test untuk komponen Model CNN (`models/model.py`):
- Pembuatan arsitektur `EmotionCNN` (forward pass, dimensi output `(B, 7)`).
- Konsistensi jumlah kelas dan urutan label `EMOTION_CLASSES`.
- Penyimpanan checkpoint model (`save_model_checkpoint`) dan pemuatan kembali (`load_trained_model`).
- Penyimpanan dan pemuatan `class_mapping.json`.
"""

from pathlib import Path
import torch

from config.settings import EMOTION_CLASSES, NUM_CLASSES, CLASS_TO_IDX
from models.model import (
    EmotionCNN,
    count_parameters,
    save_model_checkpoint,
    load_trained_model,
    save_class_mapping,
    load_class_mapping,
)


def test_emotion_cnn_forward_shape() -> None:
    """Memastikan model EmotionCNN menerima input (B, 1, 48, 48) dan menghasilkan output (B, 7)."""
    model = EmotionCNN(num_classes=NUM_CLASSES, in_channels=1)
    model.eval()

    dummy_input = torch.randn(4, 1, 48, 48)
    with torch.no_grad():
        logits = model(dummy_input)

    assert logits.shape == (4, 7), f"Output shape tidak sesuai: {logits.shape}"
    params = count_parameters(model)
    assert params["total_parameters"] > 0
    assert params["trainable_parameters"] == params["total_parameters"]


def test_class_mapping_consistency(tmp_path: Path) -> None:
    """Memastikan urutan ke-7 kelas ekspresi konsisten antara konfigurasi dan file JSON."""
    expected = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    assert EMOTION_CLASSES == expected
    assert len(CLASS_TO_IDX) == 7

    mapping_file = tmp_path / "class_mapping.json"
    save_class_mapping(mapping_file)
    loaded = load_class_mapping(mapping_file)

    assert loaded["num_classes"] == 7
    assert loaded["emotion_classes"] == expected
    for idx, cls_name in enumerate(expected):
        assert loaded["class_to_idx"][cls_name] == idx
        assert loaded["idx_to_class"][str(idx)] == cls_name


def test_save_and_load_model_checkpoint(tmp_path: Path) -> None:
    """Memastikan model dapat disimpan ke file .pth dan dimuat kembali dengan bobot yang identik."""
    device = torch.device("cpu")
    model = EmotionCNN().to(device)
    model.eval()

    ckpt_path = tmp_path / "test_best_model.pth"
    save_model_checkpoint(
        model=model,
        checkpoint_path=ckpt_path,
        epoch=5,
        val_loss=0.8123,
        val_accuracy=0.6543,
    )
    assert ckpt_path.exists()

    loaded_model, meta = load_trained_model(checkpoint_path=ckpt_path, device=device)
    assert meta["epoch"] == 5
    assert abs(meta["val_loss"] - 0.8123) < 1e-5
    assert abs(meta["val_accuracy"] - 0.6543) < 1e-5
    assert meta["emotion_classes"] == EMOTION_CLASSES

    sample_tensor = torch.randn(2, 1, 48, 48, device=device)
    with torch.no_grad():
        out_orig = model(sample_tensor)
        out_loaded = loaded_model(sample_tensor)

    assert torch.allclose(out_orig, out_loaded, atol=1e-6)
