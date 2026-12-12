"""
Unit test untuk komponen Face Detection, Emotion Predictor, dan Database SQLite (`detection/` & `database/`):
- Inisialisasi Haar Cascade Classifier (`FaceDetector`).
- Pemotongan wajah (`crop_face_region`) dan anotasi bounding box (`draw_face_annotation`).
- Prediksi ekspresi wajah (`EmotionPredictor.predict_face` & `analyze_frame`).
- Penyimpanan, pemfilteran, statistik, ekspor CSV, dan penghapusan riwayat pada SQLite (`HistoryManager`).
"""

from datetime import date
from pathlib import Path
import numpy as np
import torch

from config.settings import EMOTION_CLASSES
from models.model import EmotionCNN, save_model_checkpoint
from detection.face_detector import (
    FaceDetector,
    convert_to_grayscale,
    crop_face_region,
    draw_face_annotation,
)
from detection.emotion_predictor import EmotionPredictor
from database.history import HistoryManager


def test_face_detector_and_annotation_utilities() -> None:
    """Memastikan Haar Cascade dapat dimuat dan utilitas pemotongan/anotasi berjalan lancar."""
    detector = FaceDetector()
    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    gray = convert_to_grayscale(dummy_frame)
    assert gray.shape == (240, 320)

    # Pada kanvas hitam polos seharusnya tidak ada wajah yang terdeteksi
    faces = detector.detect_faces(dummy_frame)
    assert isinstance(faces, list)
    assert len(faces) == 0

    crop = crop_face_region(dummy_frame, (20, 30, 60, 60))
    assert crop.shape == (60, 60, 3)

    annotated = draw_face_annotation(
        dummy_frame.copy(),
        bbox=(20, 30, 60, 60),
        emotion_key="happy",
        confidence=0.88,
        below_threshold=False,
    )
    assert annotated.shape == dummy_frame.shape


def test_emotion_predictor_inference(tmp_path: Path) -> None:
    """Memastikan EmotionPredictor dapat memprediksi potongan gambar wajah dan mengembalikan 7 probabilitas."""
    model = EmotionCNN()
    ckpt_path = tmp_path / "best_model.pth"
    save_model_checkpoint(model, checkpoint_path=ckpt_path, epoch=1, val_loss=1.0, val_accuracy=0.5)

    predictor = EmotionPredictor(model_path=ckpt_path, confidence_threshold=0.3)
    assert predictor.is_loaded is True

    face_bgr = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
    result = predictor.predict_face(face_bgr)

    assert result["emotion"] in EMOTION_CLASSES
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["probabilities"]) == 7
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4


def test_sqlite_history_manager_crud(tmp_path: Path) -> None:
    """Memastikan database SQLite dapat menyimpan, memfilter, menghitung statistik, mengekspor CSV, dan menghapus riwayat."""
    test_db_path = tmp_path / "test_history.db"
    mgr = HistoryManager(db_path=test_db_path)

    row1 = mgr.log_prediction(emotion="happy", confidence=0.91, face_count=1, source="webcam")
    row2 = mgr.log_prediction(emotion="neutral", confidence=0.75, face_count=2, source="image_upload")
    row3 = mgr.log_prediction(emotion="happy", confidence=0.83, face_count=1, source="webcam")

    assert row1 > 0 and row2 > row1 and row3 > row2

    all_records = mgr.get_history()
    assert len(all_records) == 3

    happy_only = mgr.get_history(emotion_filter=["happy"])
    assert len(happy_only) == 2

    today_records = mgr.get_history(start_date=date.today(), end_date=date.today())
    assert len(today_records) == 3

    stats = mgr.get_category_statistics()
    assert stats["total_records"] == 3
    assert stats["dominant_emotion"] == "happy"
    assert stats["counts_by_emotion"]["happy"] == 2
    assert stats["counts_by_emotion"]["neutral"] == 1

    csv_text = mgr.export_to_csv(output_path=tmp_path / "export.csv")
    assert "happy" in csv_text
    assert (tmp_path / "export.csv").exists()

    deleted = mgr.clear_history()
    assert deleted == 3
    assert mgr.get_category_statistics()["total_records"] == 0
