"""
Unit test untuk komponen Dataset, Preprocessing, Training, dan Evaluasi (`training/`):
- Pemeriksaan struktur folder dataset (`inspect_fer2013_dataset`).
- Penanganan gambar rusak (corrupted file) agar tidak menyebabkan crash.
- Konsistensi transformasi preprocessing antara evaluasi dan inferensi (`preprocess_face_array`).
- Stratified split antara Training dan Validation tanpa menyentuh data Testing.
- End-to-end pengujian siklus `run_training` (1 epoch) dan `evaluate_model` pada dataset uji sementara.
"""

from pathlib import Path
import numpy as np
from PIL import Image
import torch

from config.settings import EMOTION_CLASSES
from training.dataset import (
    inspect_fer2013_dataset,
    is_valid_image,
    preprocess_face_array,
    create_dataloaders,
)
from training.train import run_training
from training.evaluate import evaluate_model


def _create_dummy_fer2013_tree(root_dir: Path, samples_per_class_train: int = 6, samples_per_class_test: int = 3) -> None:
    """Membuat struktur folder FER2013 sementara di tmp_path untuk keperluan unit testing."""
    rng = np.random.default_rng(42)
    for split_name, count in [("train", samples_per_class_train), ("test", samples_per_class_test)]:
        for cls_name in EMOTION_CLASSES:
            cls_dir = root_dir / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                arr = rng.integers(0, 255, size=(48, 48), dtype=np.uint8)
                img = Image.fromarray(arr, mode="L")
                img.save(cls_dir / f"sample_{i}.jpg")


def test_preprocess_face_array_consistency() -> None:
    """Memastikan preprocessing potongan wajah BGR dan Grayscale menghasilkan tensor (1, 1, 48, 48) terstandar."""
    dummy_bgr = np.full((100, 100, 3), 128, dtype=np.uint8)
    dummy_gray = np.full((100, 100), 128, dtype=np.uint8)

    tensor_from_bgr = preprocess_face_array(dummy_bgr)
    tensor_from_gray = preprocess_face_array(dummy_gray)

    assert tensor_from_bgr.shape == (1, 1, 48, 48)
    assert tensor_from_gray.shape == (1, 1, 48, 48)
    assert torch.allclose(tensor_from_bgr, tensor_from_gray, atol=1e-5)
    assert tensor_from_bgr.min().item() >= -1.0
    assert tensor_from_bgr.max().item() <= 1.0


def test_dataset_inspection_and_corrupted_file_handling(tmp_path: Path) -> None:
    """Memastikan dataset tervalidasi dengan benar dan gambar rusak terdeteksi serta dilewati."""
    fer_root = tmp_path / "fer2013"
    _create_dummy_fer2013_tree(fer_root, samples_per_class_train=6, samples_per_class_test=2)

    # Tambahkan 1 file gambar rusak (corrupted) di folder train/angry
    corrupted_file = fer_root / "train" / "angry" / "corrupted.jpg"
    corrupted_file.write_bytes(b"not_a_valid_jpeg_binary_content")
    assert not is_valid_image(corrupted_file)

    report = inspect_fer2013_dataset(fer_root, verify_images=True)
    assert report["is_ready"] is True
    assert report["train_total"] == 7 * 6
    assert report["test_total"] == 7 * 2
    assert len(report["corrupted_files"]) == 1

    bundle = create_dataloaders(
        dataset_root=fer_root,
        batch_size=8,
        val_split=0.2,
        verify_every_image=True,
    )
    assert bundle["counts"]["total_train"] + bundle["counts"]["total_val"] == 42
    assert bundle["counts"]["total_test"] == 14
    assert len(bundle["corrupted_files"]) == 1


def test_training_and_evaluation_pipeline(tmp_path: Path) -> None:
    """Menguji siklus training 1 epoch dan evaluasi metrik aktual secara otomatis."""
    fer_root = tmp_path / "fer2013"
    _create_dummy_fer2013_tree(fer_root, samples_per_class_train=6, samples_per_class_test=2)

    best_model_file = tmp_path / "best_model.pth"
    ckpt_file = tmp_path / "last_ckpt.pth"

    train_res = run_training(
        dataset_root=fer_root,
        epochs=1,
        batch_size=8,
        learning_rate=0.001,
        val_split=0.2,
        best_model_path=best_model_file,
        checkpoint_path=ckpt_file,
    )
    assert train_res["status"] == "completed"
    assert best_model_file.exists()

    eval_json = tmp_path / "eval_metrics.json"
    eval_txt = tmp_path / "report.txt"
    eval_csv = tmp_path / "report.csv"
    cm_png = tmp_path / "cm.png"

    eval_res = evaluate_model(
        dataset_root=fer_root,
        model_path=best_model_file,
        batch_size=8,
        metrics_json_path=eval_json,
        report_txt_path=eval_txt,
        report_csv_path=eval_csv,
        cm_plot_path=cm_png,
    )
    assert eval_res["status"] == "completed"
    assert eval_json.exists()
    assert cm_png.exists()
    assert "accuracy" in eval_res
    assert len(eval_res["per_class"]) == 7
