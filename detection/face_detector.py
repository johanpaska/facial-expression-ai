"""
Modul Face Detection menggunakan OpenCV Haar Cascade Classifier (`cv2.data.haarcascades`).
Menyediakan fungsi modular terpisah untuk:
- Mengubah frame/gambar menjadi grayscale.
- Mendeteksi satu atau banyak wajah dalam satu frame.
- Memfilter area wajah yang terlalu kecil agar tidak memicu false positive.
- Memotong (crop) area wajah dari frame.
- Menggambar bounding box dan label ekspresi beserta confidence score pada frame.
"""

from typing import List, Tuple, Optional

import cv2
import numpy as np

from config.settings import (
    HAAR_SCALE_FACTOR,
    HAAR_MIN_NEIGHBORS,
    MIN_FACE_SIZE,
    EMOTION_DISPLAY_NAMES,
    EMOTION_COLORS_BGR,
)

# Tipe koordinat bounding box: (x, y, w, h)
BoundingBox = Tuple[int, int, int, int]


def convert_to_grayscale(frame: np.ndarray) -> np.ndarray:
    """
    Mengubah frame gambar BGR/BGRA menjadi citra grayscale 1-channel.
    Jika sudah grayscale, langsung dikembalikan.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Frame gambar kosong atau tidak valid.")

    if len(frame.shape) == 2:
        return frame

    if frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        return frame[:, :, 0]


def crop_face_region(
    frame: np.ndarray,
    bbox: BoundingBox,
    padding_ratio: float = 0.0,
) -> np.ndarray:
    """
    Memotong (crop) area wajah dari frame berdasarkan koordinat `(x, y, w, h)`.
    Memastikan batas potongan tetap berada di dalam dimensi gambar.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Frame gambar kosong saat akan memotong wajah.")

    img_h, img_w = frame.shape[:2]
    x, y, w, h = bbox

    pad_w = int(w * padding_ratio)
    pad_h = int(h * padding_ratio)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Koordinat bounding box wajah tidak valid: {bbox}")

    return frame[y1:y2, x1:x2].copy()


def draw_face_annotation(
    frame_bgr: np.ndarray,
    bbox: BoundingBox,
    emotion_key: str,
    confidence: float,
    below_threshold: bool = False,
) -> np.ndarray:
    """
    Menggambar kotak pembatas (bounding box), nama ekspresi, dan skor prediksi (confidence)
    pada frame BGR.
    """
    x, y, w, h = bbox
    color = EMOTION_COLORS_BGR.get(emotion_key.lower(), (50, 205, 50))

    if below_threshold:
        color = (140, 140, 140)  # Abu-abu jika confidence di bawah ambang batas
        display_label = f"Uncertain ({emotion_key.capitalize()}: {confidence * 100:.1f}%)"
    else:
        readable_name = EMOTION_DISPLAY_NAMES.get(emotion_key.lower(), emotion_key.capitalize())
        display_label = f"{readable_name}: {confidence * 100:.1f}%"

    # Gambar kotak pembatas utama
    cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)

    # Buat latar belakang teks di atas kotak agar mudah dibaca
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(display_label, font, font_scale, thickness)

    label_y1 = max(0, y - text_h - baseline - 8)
    label_y2 = y if y - text_h - baseline - 8 >= 0 else y + text_h + baseline + 8
    label_x2 = min(frame_bgr.shape[1], x + text_w + 10)

    cv2.rectangle(frame_bgr, (x, label_y1), (label_x2, label_y2), color, cv2.FILLED)

    text_y = label_y2 - baseline - 4 if label_y1 < y else label_y2 - 4
    cv2.putText(
        frame_bgr,
        display_label,
        (x + 5, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    return frame_bgr


class FaceDetector:
    """
    Detektor wajah berbasis OpenCV Haar Cascade Classifier (`haarcascade_frontalface_default.xml`).
    Mendukung deteksi banyak wajah sekaligus dalam satu frame dan memfilter wajah berukuran terlalu kecil.
    """

    def __init__(
        self,
        scale_factor: float = HAAR_SCALE_FACTOR,
        min_neighbors: int = HAAR_MIN_NEIGHBORS,
        min_face_size: Tuple[int, int] = MIN_FACE_SIZE,
        cascade_filename: str = "haarcascade_frontalface_default.xml",
    ):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size

        cascade_path = cv2.data.haarcascades + cascade_filename
        self.classifier = cv2.CascadeClassifier(cascade_path)
        if self.classifier.empty():
            raise RuntimeError(
                f"Gagal memuat Haar Cascade Classifier dari path: {cascade_path}"
            )

    def detect_faces(
        self,
        frame: np.ndarray,
        equalize_hist: bool = True,
    ) -> List[BoundingBox]:
        """
        Mendeteksi keberadaan wajah manusia pada frame gambar.
        Mengembalikan daftar bounding box `(x, y, w, h)` yang diurutkan dari kiri ke kanan.
        """
        gray = convert_to_grayscale(frame)
        if equalize_hist:
            gray = cv2.equalizeHist(gray)

        detections = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_face_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if detections is None or len(detections) == 0:
            return []

        valid_boxes: List[BoundingBox] = []
        min_w, min_h = self.min_face_size
        for (x, y, w, h) in detections:
            if w >= min_w and h >= min_h:
                valid_boxes.append((int(x), int(y), int(w), int(h)))

        # Urutkan dari posisi X terkecil (kiri ke kanan) agar konsisten
        valid_boxes.sort(key=lambda b: (b[0], b[1]))
        return valid_boxes
