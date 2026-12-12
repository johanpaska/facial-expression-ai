"""
Entry Point CLI untuk Real-Time Webcam Facial Expression Recognition maupun Pengujian Gambar.
Dapat dijalankan dengan perintah:
    python main.py
atau untuk menguji satu gambar dari terminal:
    python main.py --image path/ke/gambar.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2

from config.settings import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE_THRESHOLD,
    BEST_MODEL_PATH,
    SAVE_DETECTED_FACES_DEFAULT,
)
from detection.webcam import run_realtime_webcam
from detection.face_detector import FaceDetector
from detection.emotion_predictor import EmotionPredictor
from database.history import HistoryManager


def predict_single_image_cli(
    image_path: Path,
    model_path: Path = BEST_MODEL_PATH,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    output_path: Path | None = None,
    show_window: bool = False,
) -> int:
    """Melakukan deteksi wajah dan prediksi ekspresi pada file gambar melalui CLI."""
    if not image_path.exists():
        print(f"[ERROR] File gambar tidak ditemukan: {image_path}")
        return 1

    if not model_path.exists():
        print(
            f"[ERROR] File model terlatih belum ditemukan di: {model_path}\n"
            "Silakan latih model terlebih dahulu dengan perintah:\n"
            "  python -m training.train"
        )
        return 1

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"[ERROR] Gagal membaca gambar: {image_path}")
        return 1

    detector = FaceDetector()
    predictor = EmotionPredictor(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
    )
    annotated_bgr, detections = predictor.analyze_frame(img_bgr, detector, draw_annotations=True)

    # Jika gambar adalah potongan wajah 48x48 dan tidak terdeteksi oleh Haar Cascade
    if len(detections) == 0:
        pred = predictor.predict_face(img_bgr)
        h, w = img_bgr.shape[:2]
        detections = [{"face_index": 1, "bbox": (0, 0, w, h), "face_crop_bgr": img_bgr, **pred}]

    history_mgr = HistoryManager()
    print("=" * 65)
    print(f"HASIL IDENTIFIKASI GAMBAR: {image_path.name}")
    print(f"Jumlah Wajah Terdeteksi  : {len(detections)}")
    print("-" * 65)
    for det in detections:
        print(
            f"  Wajah #{det['face_index']} | BBox={det['bbox']} | "
            f"Ekspresi={det['display_name']} | Confidence={det['confidence']*100:.2f}%"
        )
        history_mgr.log_prediction(
            emotion=det["emotion"],
            confidence=det["confidence"],
            face_count=len(detections),
            source="cli_image",
        )
    print("=" * 65)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated_bgr)
        print(f"Gambar hasil anotasi disimpan ke: {output_path}")

    if show_window:
        cv2.imshow("Hasil Prediksi Gambar - Tekan Tombol Apa Saja untuk Tutup", annotated_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aplikasi Real-Time Facial Expression Recognition menggunakan CNN (PyTorch & OpenCV)."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=f"Indeks kamera webcam (default: {DEFAULT_CAMERA_INDEX})",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="Path menuju file model terbaik (.pth)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Ambang batas confidence prediksi (default: {DEFAULT_CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Opsional: Path file gambar untuk melakukan prediksi gambar statis tanpa membuka webcam.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Opsional: Path penyimpanan gambar hasil anotasi jika menggunakan --image.",
    )
    parser.add_argument(
        "--save-faces",
        action="store_true",
        default=SAVE_DETECTED_FACES_DEFAULT,
        help="Aktifkan penyimpanan potongan gambar wajah secara permanen (default: nonaktif).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path)

    if args.image:
        out_path = Path(args.output) if args.output else None
        return predict_single_image_cli(
            image_path=Path(args.image),
            model_path=model_path,
            confidence_threshold=args.threshold,
            output_path=out_path,
        )

    try:
        run_realtime_webcam(
            camera_index=args.camera,
            model_path=model_path,
            confidence_threshold=args.threshold,
            log_to_db=True,
            save_face_images=args.save_faces,
        )
        return 0
    except FileNotFoundError as fnf_err:
        print(f"\n[PERINGATAN MODEL BELUM TERSEDIA]\n{fnf_err}")
        return 1
    except RuntimeError as cam_err:
        print(f"\n[PERINGATAN PERANGKAT KAMERA]\n{cam_err}")
        return 1
    except KeyboardInterrupt:
        print("\nProgram dihentikan oleh pengguna.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
