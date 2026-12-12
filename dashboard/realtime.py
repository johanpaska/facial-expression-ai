"""
Halaman B: Real-Time Detection (Integrasi Webcam pada Streamlit).
Menampilkan:
- Tampilan webcam secara langsung (atau Snapshot Kamera sebagai alternatif).
- Bounding box wajah, label ekspresi, dan confidence score.
- Status kamera (Aktif / Berhenti / Tidak Tersedia).
- Tombol Mulai dan Berhenti yang dikelola dengan aman serta memastikan kamera selalu ditutup
  dengan benar (`release_webcam`) saat dihentikan.
"""

import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config.settings import (
    BEST_MODEL_PATH,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE_THRESHOLD,
    EMOTION_DISPLAY_NAMES,
    SAVE_DETECTED_FACES_DEFAULT,
)
from detection.face_detector import FaceDetector
from detection.emotion_predictor import EmotionPredictor
from detection.webcam import (
    initialize_webcam,
    read_webcam_frame,
    release_webcam,
    draw_hud_overlay,
)
from database.history import HistoryManager


def render_realtime_page() -> None:
    """Merender halaman deteksi ekspresi wajah real-time menggunakan webcam."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Real-Time Webcam Facial Expression Detection</h1>
            <p>Deteksi multi-wajah dan identifikasi ekspresi secara langsung menggunakan OpenCV Haar Cascade & PyTorch CNN</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>Catatan Etis & Teknis:</b> Hasil prediksi yang ditampilkan merupakan estimasi pola visual ekspresi wajah
            berdasarkan model Convolutional Neural Network (CNN) yang dilatih pada dataset FER2013, dan <b>bukan</b> merupakan
            kepastian kondisi psikologis atau emosi internal seseorang.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not BEST_MODEL_PATH.exists():
        st.error(
            f"**File model terlatih belum ditemukan di `{BEST_MODEL_PATH}`.**\n\n"
            "Silakan latih model terlebih dahulu melalui terminal dengan perintah:\n"
            "```powershell\npython -m training.train\n```"
        )
        return

    # Panel Konfigurasi Kamera & Inferensi
    cfg_col1, cfg_col2, cfg_col3, cfg_col4 = st.columns(4)
    with cfg_col1:
        camera_index = st.number_input(
            "Indeks Kamera (Webcam):",
            min_value=0,
            max_value=5,
            value=DEFAULT_CAMERA_INDEX,
            step=1,
            help="Gunakan 0 untuk webcam bawaan laptop, atau 1/2 untuk USB webcam eksternal.",
        )
    with cfg_col2:
        confidence_threshold = st.slider(
            "Confidence Threshold:",
            min_value=0.10,
            max_value=0.90,
            value=float(DEFAULT_CONFIDENCE_THRESHOLD),
            step=0.05,
            help="Prediksi dengan skor di bawah ambang batas ini akan ditandai sebagai 'Uncertain'.",
        )
    with cfg_col3:
        log_to_db = st.checkbox(
            "Simpan ke Riwayat SQLite",
            value=True,
            help="Mencatat hasil deteksi secara berkala ke database lokal.",
        )
    with cfg_col4:
        save_face_crop = st.checkbox(
            "Simpan Potongan Gambar Wajah",
            value=SAVE_DETECTED_FACES_DEFAULT,
            help="Secara default dinonaktifkan demi privasi. Aktifkan hanya jika ingin menyimpan file gambar wajah ke folder results/saved_faces/.",
        )

    tab_stream, tab_snapshot = st.tabs(
        ["📹 Mode Streaming Webcam (OpenCV)", "📸 Mode Snapshot Kamera"]
    )

    # =========================================================================
    # TAB 1: STREAMING WEBCAM LOKAL DENGAN TOMBOL MULAI & BERHENTI
    # =========================================================================
    with tab_stream:
        if "webcam_streaming" not in st.session_state:
            st.session_state.webcam_streaming = False

        btn_col1, btn_col2, status_col = st.columns([1.0, 1.0, 2.0])

        with btn_col1:
            start_clicked = st.button(
                "▶️ Mulai Kamera",
                type="primary",
                use_container_width=True,
                disabled=st.session_state.webcam_streaming,
            )
        with btn_col2:
            stop_clicked = st.button(
                "⏹️ Hentikan Kamera",
                type="secondary",
                use_container_width=True,
                disabled=not st.session_state.webcam_streaming,
            )

        if start_clicked:
            st.session_state.webcam_streaming = True
            st.rerun()

        if stop_clicked:
            st.session_state.webcam_streaming = False
            st.rerun()

        status_placeholder = status_col.empty()
        video_placeholder = st.empty()
        details_placeholder = st.empty()

        if not st.session_state.webcam_streaming:
            status_placeholder.info("Status Kamera: **Nonaktif (Siap Dijalankan)**")
            st.caption(
                "Tip: Anda juga dapat menjalankan mode webcam native OpenCV berkecepatan tinggi melalui terminal "
                "dengan perintah `python main.py` (mendukung tombol keluar keyboard `Q`)."
            )
        else:
            face_detector = FaceDetector()
            predictor = EmotionPredictor(
                model_path=BEST_MODEL_PATH,
                confidence_threshold=confidence_threshold,
            )
            history_mgr = HistoryManager() if log_to_db else None

            cap = None
            try:
                status_placeholder.warning(f"Membuka kamera pada indeks {camera_index}...")
                cap = initialize_webcam(camera_index=int(camera_index))
                status_placeholder.success(
                    f"Status Kamera: **Aktif (Indeks {camera_index})** — Klik tombol 'Hentikan Kamera' untuk menutup."
                )

                last_db_log = 0.0
                prev_time = time.time()

                while st.session_state.webcam_streaming:
                    ok, frame_bgr = read_webcam_frame(cap)
                    if not ok or frame_bgr is None:
                        status_placeholder.error(
                            "Gagal membaca frame dari kamera. Kamera mungkin terputus."
                        )
                        st.session_state.webcam_streaming = False
                        break

                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now

                    annotated_bgr, detections = predictor.analyze_frame(
                        frame_bgr=frame_bgr,
                        face_detector=face_detector,
                        draw_annotations=True,
                    )

                    # Catat ke SQLite setiap 2 detik jika ada wajah di atas threshold
                    if (
                        history_mgr is not None
                        and len(detections) > 0
                        and (now - last_db_log) >= 2.0
                    ):
                        for det in detections:
                            if not det["below_threshold"]:
                                history_mgr.log_prediction(
                                    emotion=det["emotion"],
                                    confidence=det["confidence"],
                                    face_count=len(detections),
                                    source="webcam_dashboard",
                                    face_crop_bgr=det["face_crop_bgr"],
                                    save_face_image=save_face_crop,
                                )
                        last_db_log = now

                    draw_hud_overlay(
                        annotated_bgr,
                        fps=fps,
                        face_count=len(detections),
                        confidence_threshold=confidence_threshold,
                    )

                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(
                        annotated_rgb,
                        channels="RGB",
                        use_container_width=True,
                    )

                    if detections:
                        rows = []
                        for d in detections:
                            rows.append(
                                {
                                    "Wajah #": d["face_index"],
                                    "Ekspresi Terdeteksi": d["display_name"],
                                    "Skor Prediksi (Confidence)": f"{d['confidence'] * 100:.2f}%",
                                    "Status Threshold": "Valid"
                                    if not d["below_threshold"]
                                    else "Di Bawah Threshold",
                                }
                            )
                        details_placeholder.dataframe(
                            pd.DataFrame(rows),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        details_placeholder.caption("Belum ada wajah yang terdeteksi pada frame saat ini.")

                    time.sleep(0.03)

            except RuntimeError as cam_err:
                status_placeholder.error(f"**Kamera Gagal Dibuka:** {cam_err}")
                st.session_state.webcam_streaming = False
            finally:
                release_webcam(cap)

    # =========================================================================
    # TAB 2: SNAPSHOT KAMERA LANGSUNG
    # =========================================================================
    with tab_snapshot:
        st.write(
            "Ambil foto langsung dari webcam untuk mendeteksi satu atau beberapa wajah beserta distribusi "
            "probabilitas ke-7 kelas ekspresi secara detail."
        )
        cam_photo = st.camera_input("Ambil Gambar dari Webcam")
        if cam_photo is not None:
            file_bytes = np.asarray(bytearray(cam_photo.read()), dtype=np.uint8)
            frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame_bgr is None:
                st.error("Gagal mendekode gambar dari kamera.")
            else:
                face_detector = FaceDetector()
                predictor = EmotionPredictor(
                    model_path=BEST_MODEL_PATH,
                    confidence_threshold=confidence_threshold,
                )
                annotated_bgr, results = predictor.analyze_frame(
                    frame_bgr=frame_bgr,
                    face_detector=face_detector,
                    draw_annotations=True,
                )

                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                st.image(
                    annotated_rgb,
                    caption=f"Hasil Deteksi ({len(results)} Wajah Terdeteksi)",
                    use_container_width=True,
                )

                if len(results) == 0:
                    st.warning("Tidak ada wajah yang terdeteksi pada tangkapan gambar ini.")
                else:
                    history_mgr = HistoryManager() if log_to_db else None
                    for det in results:
                        if history_mgr is not None and not det["below_threshold"]:
                            history_mgr.log_prediction(
                                emotion=det["emotion"],
                                confidence=det["confidence"],
                                face_count=len(results),
                                source="webcam_snapshot",
                                face_crop_bgr=det["face_crop_bgr"],
                                save_face_image=save_face_crop,
                            )
                        st.success(
                            f"**Wajah #{det['face_index']}**: {det['display_name']} "
                            f"(Confidence: **{det['confidence'] * 100:.2f}%**)"
                        )
