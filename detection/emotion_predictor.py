"""
Modul Prediksi Ekspresi Wajah menggunakan model CNN terlatih.
Menangani:
- Pemuatan model terbaik (`best_model.pth`) dan pemetaan kelas (`class_mapping.json`).
- Preprocessing potongan wajah agar konsisten 100% dengan proses training.
- Inferensi ekspresi beserta perhitungan probabilitas Softmax untuk ke-7 kelas.
- Deteksi dan prediksi multi-wajah sekaligus pada satu gambar/frame.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config.settings import (
    BEST_MODEL_PATH,
    EMOTION_CLASSES,
    EMOTION_DISPLAY_NAMES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    get_device,
)
from models.model import load_trained_model, EmotionCNN
from training.dataset import preprocess_face_array
from detection.face_detector import (
    FaceDetector,
    crop_face_region,
    draw_face_annotation,
)


class EmotionPredictor:
    """
    Melakukan inferensi ekspresi wajah menggunakan model EmotionCNN terlatih.
    Secara default memuat `models/best_model.pth` yang merupakan model terbaik berdasarkan
    validation loss.
    """

    def __init__(
        self,
        model_path: Path = BEST_MODEL_PATH,
        device: Optional[torch.device] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        model_instance: Optional[EmotionCNN] = None,
    ):
        self.model_path = Path(model_path)
        self.device = device or get_device()
        self.confidence_threshold = confidence_threshold
        self.emotion_classes = EMOTION_CLASSES
        self.metadata: Dict[str, Any] = {}

        if model_instance is not None:
            self.model = model_instance.to(self.device)
            self.model.eval()
            self.is_loaded = True
        elif self.model_path.exists():
            self.model, self.metadata = load_trained_model(
                checkpoint_path=self.model_path,
                device=self.device,
            )
            self.emotion_classes = self.metadata.get("emotion_classes", EMOTION_CLASSES)
            self.is_loaded = True
        else:
            self.model = None
            self.is_loaded = False

    @torch.no_grad()
    def predict_face(self, face_img: np.ndarray) -> Dict[str, Any]:
        """
        Melakukan prediksi ekspresi pada satu potongan gambar wajah (numpy array BGR atau Grayscale).

        Returns:
            Dictionary berisi:
            - `emotion`: nama kelas ekspresi ('happy', 'neutral', dll)
            - `display_name`: label lengkap ('Happy (Senang)', dll)
            - `confidence`: skor probabilitas tertinggi (0.0 - 1.0)
            - `below_threshold`: True jika confidence < confidence_threshold
            - `probabilities`: dict probabilitas untuk seluruh 7 kelas ekspresi
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError(
                f"Model CNN belum dimuat karena file `{self.model_path}` belum tersedia. "
                "Silakan jalankan training terlebih dahulu (`python -m training.train`)."
            )

        input_tensor = preprocess_face_array(face_img).to(self.device)
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_emotion = self.emotion_classes[top_idx]
        top_confidence = float(probs[top_idx])

        prob_dict = {
            self.emotion_classes[i]: float(probs[i])
            for i in range(len(self.emotion_classes))
        }

        return {
            "emotion": top_emotion,
            "display_name": EMOTION_DISPLAY_NAMES.get(top_emotion, top_emotion.capitalize()),
            "confidence": top_confidence,
            "below_threshold": top_confidence < self.confidence_threshold,
            "probabilities": prob_dict,
        }

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        face_detector: FaceDetector,
        draw_annotations: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Mendeteksi seluruh wajah dalam satu frame BGR, melakukan prediksi ekspresi CNN
        pada setiap wajah, dan menggambar bounding box beserta skor prediksinya.

        Returns:
            Tuple `(annotated_frame_bgr, list_of_face_results)`
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Frame gambar kosong atau tidak valid.")

        annotated = frame_bgr.copy()
        bboxes = face_detector.detect_faces(frame_bgr)
        results: List[Dict[str, Any]] = []

        for idx, bbox in enumerate(bboxes, start=1):
            face_crop = crop_face_region(frame_bgr, bbox)
            pred = self.predict_face(face_crop)

            face_result = {
                "face_index": idx,
                "bbox": bbox,
                "face_crop_bgr": face_crop,
                **pred,
            }
            results.append(face_result)

            if draw_annotations:
                draw_face_annotation(
                    annotated,
                    bbox=bbox,
                    emotion_key=pred["emotion"],
                    confidence=pred["confidence"],
                    below_threshold=pred["below_threshold"],
                )

        return annotated, results
