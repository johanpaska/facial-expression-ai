"""
Halaman C: Image Prediction (Pengujian Menggunakan Gambar dari Komputer).
Fitur:
- Upload gambar dari komputer (JPG, JPEG, PNG, BMP, WEBP).
- Preview gambar asli vs gambar hasil deteksi dengan bounding box.
- Deteksi satu atau beberapa wajah sekaligus.
- Identifikasi ekspresi wajah dan menampilkan confidence score beserta grafik distribusi
  probabilitas ke-7 kelas untuk setiap wajah yang terdeteksi.
- Opsi jika gambar yang diunggah sudah berupa potongan wajah berukuran kecil (48x48) dari dataset FER2013.
"""

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from config.settings import (
    BEST_MODEL_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    EMOTION_CLASSES,
    EMOTION_DISPLAY_NAMES,
    EMOTION_COLORS_HEX,
    SAVE_DETECTED_FACES_DEFAULT,
)
from detection.face_detector import FaceDetector
from detection.emotion_predictor import EmotionPredictor
from database.history import HistoryManager


def render_image_prediction_page() -> None:
    """Merender halaman pengujian prediksi ekspresi menggunakan unggahan file gambar."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Image Facial Expression Prediction</h1>
            <p>Unggah gambar dari komputer untuk mendeteksi wajah dan mengklasifikasikan ekspresi menggunakan model CNN</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not BEST_MODEL_PATH.exists():
        st.error(
            f"**File model terlatih belum ditemukan di `{BEST_MODEL_PATH}`.**\n\n"
            "Jalankan `python -m training.train` terlebih dahulu agar fitur prediksi dapat digunakan."
        )
        return

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        conf_thresh = st.slider(
            "Confidence Threshold:",
            min_value=0.10,
            max_value=0.90,
            value=float(DEFAULT_CONFIDENCE_THRESHOLD),
            step=0.05,
        )
    with ctrl2:
        fallback_full_crop = st.checkbox(
            "Fallback Prediksi Gambar Utuh",
            value=True,
            help="Jika gambar adalah potongan wajah ketat (mis. sampel FER2013 48x48) dan Haar Cascade tidak menemukan konteks wajah penuh, analisis seluruh gambar sebagai 1 wajah.",
        )
    with ctrl3:
        record_db = st.checkbox("Simpan Hasil ke Riwayat SQLite", value=True)
    with ctrl4:
        save_crop = st.checkbox(
            "Simpan File Potongan Wajah",
            value=SAVE_DETECTED_FACES_DEFAULT,
            help="Default nonaktif demi privasi.",
        )

    uploaded_file = st.file_uploader(
        "Pilih file gambar wajah (JPG, JPEG, PNG, BMP, WEBP):",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is not None:
        raw_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)

        if img_bgr is None:
            st.error("File gambar rusak atau format tidak dapat dibaca oleh OpenCV.")
            return

        face_detector = FaceDetector()
        predictor = EmotionPredictor(
            model_path=BEST_MODEL_PATH,
            confidence_threshold=conf_thresh,
        )

        annotated_bgr, detections = predictor.analyze_frame(
            frame_bgr=img_bgr,
            face_detector=face_detector,
            draw_annotations=True,
        )

        # Jika tidak ada wajah yang terdeteksi oleh Haar Cascade dan opsi fallback aktif
        used_fallback = False
        if len(detections) == 0 and fallback_full_crop:
            used_fallback = True
            h, w = img_bgr.shape[:2]
            pred_single = predictor.predict_face(img_bgr)
            detections = [
                {
                    "face_index": 1,
                    "bbox": (0, 0, w, h),
                    "face_crop_bgr": img_bgr,
                    **pred_single,
                }
            ]

        # Tampilkan perbandingan Gambar Asli vs Hasil Deteksi
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.subheader("Preview Gambar Asli")
            st.image(
                cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                caption=f"Nama File: {uploaded_file.name} ({img_bgr.shape[1]}x{img_bgr.shape[0]} px)",
                use_container_width=True,
            )

        with img_col2:
            st.subheader("Hasil Deteksi & Bounding Box")
            st.image(
                cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                caption=f"Terdeteksi {len(detections)} Wajah"
                + (" (Mode Gambar Wajah Utuh)" if used_fallback else ""),
                use_container_width=True,
            )

        if len(detections) == 0:
            st.warning(
                "Tidak ditemukan wajah manusia pada gambar ini. Pastikan wajah menghadap ke depan dengan pencahayaan yang cukup."
            )
            return

        if used_fallback:
            st.info(
                "Haar Cascade tidak mendeteksi konteks kepala utuh (umum terjadi pada gambar yang sudah di-crop ketat seperti dataset FER2013 48×48). "
                "Sistem secara otomatis menganalisis keseluruhan area gambar sebagai wajah."
            )

        # Simpan ke database SQLite jika diaktifkan
        if record_db:
            history_mgr = HistoryManager()
            for det in detections:
                history_mgr.log_prediction(
                    emotion=det["emotion"],
                    confidence=det["confidence"],
                    face_count=len(detections),
                    source="image_upload",
                    face_crop_bgr=det["face_crop_bgr"],
                    save_face_image=save_crop,
                )

        st.markdown("---")
        st.subheader(f"Detail Hasil Identifikasi ({len(detections)} Wajah)")

        for det in detections:
            with st.container():
                c_face, c_info, c_chart = st.columns([0.8, 1.3, 1.9])

                with c_face:
                    crop_rgb = cv2.cvtColor(det["face_crop_bgr"], cv2.COLOR_BGR2RGB)
                    st.image(
                        crop_rgb,
                        caption=f"Wajah #{det['face_index']} (BBox: {det['bbox']})",
                        width=150,
                    )

                with c_info:
                    st.markdown(f"### Wajah #{det['face_index']}: **{det['display_name']}**")
                    st.metric(
                        label="Skor Prediksi (Confidence)",
                        value=f"{det['confidence'] * 100:.2f}%",
                    )
                    if det["below_threshold"]:
                        st.warning(
                            f"Skor berada di bawah ambang batas confidence ({conf_thresh*100:.0f}%)."
                        )
                    else:
                        st.success("Prediksi memenuhi ambang batas confidence.")

                with c_chart:
                    probs = det["probabilities"]
                    fig, ax = plt.subplots(figsize=(5.5, 2.6), dpi=110)
                    y_labels = [EMOTION_DISPLAY_NAMES[c] for c in EMOTION_CLASSES]
                    x_vals = [probs.get(c, 0.0) * 100.0 for c in EMOTION_CLASSES]
                    bar_colors = [EMOTION_COLORS_HEX[c] for c in EMOTION_CLASSES]

                    y_pos = np.arange(len(EMOTION_CLASSES))
                    ax.barh(y_pos, x_vals, color=bar_colors, edgecolor="#1E293B", height=0.65)
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(y_labels, fontsize=8)
                    ax.invert_yaxis()
                    ax.set_xlim(0, 105)
                    ax.set_xlabel("Probabilitas (%)", fontsize=8)
                    ax.set_title("Distribusi Probabilitas 7 Kelas Ekspresi", fontsize=9, fontweight="bold")
                    ax.grid(axis="x", linestyle="--", alpha=0.4)

                    for i, v in enumerate(x_vals):
                        ax.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=7.5)

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                st.markdown("---")
