"""
Modul Integrasi Webcam Real-Time menggunakan OpenCV.
Menyediakan fungsi terpisah untuk:
- Inisialisasi kamera (`initialize_webcam`) dengan fallback backend Windows DirectShow (`CAP_DSHOW`).
- Membaca frame (`read_webcam_frame`) dengan penanganan error yang jelas.
- Menutup kamera dengan aman (`release_webcam`).
- Menjalankan loop deteksi ekspresi wajah real-time (`run_realtime_webcam`) dengan tombol keluar `Q`.
"""

import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import (
    DEFAULT_CAMERA_INDEX,
    WEBCAM_FRAME_WIDTH,
    WEBCAM_FRAME_HEIGHT,
    DEFAULT_CONFIDENCE_THRESHOLD,
    BEST_MODEL_PATH,
    SAVE_DETECTED_FACES_DEFAULT,
)
from detection.face_detector import FaceDetector
from detection.emotion_predictor import EmotionPredictor
from database.history import HistoryManager


def initialize_webcam(
    camera_index: int = DEFAULT_CAMERA_INDEX,
    width: int = WEBCAM_FRAME_WIDTH,
    height: int = WEBCAM_FRAME_HEIGHT,
) -> cv2.VideoCapture:
    """
    Menginisialisasi akses ke webcam menggunakan OpenCV.
    Pada Windows, mencoba backend DirectShow (`cv2.CAP_DSHOW`) terlebih dahulu agar pembukaan
    kamera lebih cepat dan stabil, lalu fallback ke backend default jika diperlukan.

    Raises:
        RuntimeError: Jika kamera tidak tersedia atau gagal dibuka.
    """
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Kamera pada indeks {camera_index} tidak tersedia atau gagal dibuka. "
            "Pastikan webcam terhubung dan tidak sedang digunakan oleh aplikasi lain."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_webcam_frame(cap: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Membaca satu frame dari objek `cv2.VideoCapture` yang aktif.
    Mengembalikan `(success, frame_bgr)`.
    """
    if cap is None or not cap.isOpened():
        return False, None

    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        return False, None

    return True, frame


def release_webcam(cap: Optional[cv2.VideoCapture]) -> None:
    """Menutup akses kamera dan menghancurkan jendela OpenCV dengan aman."""
    if cap is not None:
        try:
            if cap.isOpened():
                cap.release()
        except Exception:
            pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    fps: float,
    face_count: int,
    confidence_threshold: float,
) -> np.ndarray:
    """
    Menampilkan informasi status (FPS, jumlah wajah terdeteksi, threshold, dan disclaimer etis)
    pada jendela webcam.
    """
    h, w = frame_bgr.shape[:2]

    # Banner status atas
    cv2.rectangle(frame_bgr, (0, 0), (w, 34), (25, 25, 25), cv2.FILLED)
    status_text = (
        f"FPS: {fps:.1f} | Wajah Terdeteksi: {face_count} | "
        f"Threshold: {confidence_threshold * 100:.0f}% | Tekan 'Q' untuk Keluar"
    )
    cv2.putText(
        frame_bgr,
        status_text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    # Banner catatan di bagian bawah agar hasil prediksi tidak dianggap kepastian kondisi psikologis
    cv2.rectangle(frame_bgr, (0, h - 26), (w, h), (25, 25, 25), cv2.FILLED)
    disclaimer = (
        "Catatan: Prediksi visual pola ekspresi wajah (CNN), bukan kepastian emosi/kondisi psikologis."
    )
    cv2.putText(
        frame_bgr,
        disclaimer,
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 210, 220),
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


def run_realtime_webcam(
    camera_index: int = DEFAULT_CAMERA_INDEX,
    model_path: Path = BEST_MODEL_PATH,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    log_to_db: bool = True,
    log_interval_seconds: float = 2.0,
    save_face_images: bool = SAVE_DETECTED_FACES_DEFAULT,
) -> None:
    """
    Menjalankan aplikasi deteksi ekspresi wajah secara real-time melalui jendela OpenCV.
    Mendukung multi-wajah, pencatatan riwayat ke SQLite secara berkala, dan penghentian
    aman menggunakan tombol keyboard `Q`.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model terlatih belum ditemukan di: {model_path}\n"
            "Silakan jalankan training terlebih dahulu dengan perintah:\n"
            "  python -m training.train"
        )

    face_detector = FaceDetector()
    predictor = EmotionPredictor(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
    )
    history_manager = HistoryManager() if log_to_db else None

    cap: Optional[cv2.VideoCapture] = None
    window_name = "Real-Time Facial Expression Recognition (CNN) - Tekan Q untuk Keluar"

    try:
        print(f"Membuka kamera pada indeks {camera_index}...")
        cap = initialize_webcam(camera_index=camera_index)
        print("Kamera berhasil dibuka! Tekan tombol 'Q' pada jendela video untuk berhenti.")

        last_log_time = 0.0
        prev_frame_time = time.time()

        while True:
            success, frame = read_webcam_frame(cap)
            if not success or frame is None:
                print("[PERINGATAN] Gagal membaca frame dari kamera. Menghentikan sesi webcam.")
                break

            now = time.time()
            dt = max(now - prev_frame_time, 1e-6)
            fps = 1.0 / dt
            prev_frame_time = now

            annotated_frame, detections = predictor.analyze_frame(
                frame_bgr=frame,
                face_detector=face_detector,
                draw_annotations=True,
            )

            # Catat ke database SQLite sesuai interval agar database tidak dibanjiri setiap milidetik
            if (
                history_manager is not None
                and len(detections) > 0
                and (now - last_log_time) >= log_interval_seconds
            ):
                for det in detections:
                    if not det["below_threshold"]:
                        history_manager.log_prediction(
                            emotion=det["emotion"],
                            confidence=det["confidence"],
                            face_count=len(detections),
                            source="webcam",
                            face_crop_bgr=det["face_crop_bgr"],
                            save_face_image=save_face_images,
                        )
                last_log_time = now

            draw_hud_overlay(
                annotated_frame,
                fps=fps,
                face_count=len(detections),
                confidence_threshold=confidence_threshold,
            )

            cv2.imshow(window_name, annotated_frame)

            # Keluar jika pengguna menekan tombol 'q' atau 'Q'
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                print("Tombol 'Q' ditekan. Menutup aplikasi webcam...")
                break

    finally:
        release_webcam(cap)
        print("Kamera telah ditutup dengan aman.")
