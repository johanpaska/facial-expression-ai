"""
Halaman F: About.
Menampilkan:
- Deskripsi proyek & tujuan sistem.
- Teknologi yang digunakan.
- Detail arsitektur Convolutional Neural Network (CNN) beserta jumlah parameter aktual.
- Informasi dataset FER2013.
- Cara kerja sistem dari input kamera hingga pencatatan database.
"""

import pandas as pd
import streamlit as st

from models.model import EmotionCNN, count_parameters
from config.settings import (
    EMOTION_CLASSES,
    EMOTION_DISPLAY_NAMES,
    IMAGE_SIZE,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
)


def render_about_page() -> None:
    """Merender halaman informasi arsitektur dan dokumentasi proyek."""
    st.markdown(
        """
        <div class="main-header">
            <h1>About the Project & System Architecture</h1>
            <p>Dokumentasi teknis, spesifikasi arsitektur Convolutional Neural Network (CNN), dan alur kerja sistem</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Deskripsi Proyek")
    st.write(
        """
        Proyek **"Implementasi Computer Vision Menggunakan Convolutional Neural Network (CNN) untuk Identifikasi
        Ekspresi Wajah Secara Real-Time"** merupakan sistem kecerdasan buatan end-to-end yang dirancang untuk
        mendeteksi wajah manusia melalui kamera (webcam) maupun file gambar statis, kemudian mengklasifikasikan
        pola ekspresi wajah ke dalam 7 kategori standar dataset **FER2013**.

        Sistem ini dibangun secara modular menggunakan **Python 3.12**, **PyTorch**, **OpenCV**, **SQLite**, dan
        **Streamlit**, serta dioptimalkan agar dapat berjalan secara lancar menggunakan **CPU** maupun **GPU (CUDA)**
        secara offline pada sistem operasi Windows 10/11.
        """
    )

    st.markdown("---")

    col_tech, col_data = st.columns(2)
    with col_tech:
        st.subheader("2. Teknologi yang Digunakan")
        tech_df = pd.DataFrame(
            [
                {"Komponen": "Bahasa Pemrograman", "Teknologi": "Python 3.12"},
                {"Komponen": "Deep Learning Framework", "Teknologi": "PyTorch & Torchvision"},
                {"Komponen": "Computer Vision & Face Detection", "Teknologi": "OpenCV (Haar Cascade Classifier)"},
                {"Komponen": "Image Processing", "Teknologi": "NumPy & Pillow (PIL)"},
                {"Komponen": "Evaluasi & Metrik ML", "Teknologi": "Scikit-Learn, Matplotlib, Seaborn"},
                {"Komponen": "Dashboard Interaktif", "Teknologi": "Streamlit"},
                {"Komponen": "Penyimpanan Riwayat Lokal", "Teknologi": "SQLite3"},
            ]
        )
        st.dataframe(tech_df, use_container_width=True, hide_index=True)

    with col_data:
        st.subheader("3. Informasi Dataset (FER2013)")
        st.markdown(
            """
            - **Nama Dataset**: Facial Expression Recognition 2013 (FER2013)
            - **Sumber Resmi**: [Kaggle - msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)
            - **Karakteristik Citra**: Citra wajah grayscale berukuran `48 × 48` piksel.
            - **7 Kategori Kelas**:
            """
        )
        for idx, cls_key in enumerate(EMOTION_CLASSES, start=1):
            st.markdown(f"  {idx}. `{cls_key}` — **{EMOTION_DISPLAY_NAMES[cls_key]}**")

    st.markdown("---")

    st.subheader("4. Arsitektur Convolutional Neural Network (EmotionCNN)")
    temp_model = EmotionCNN()
    params = count_parameters(temp_model)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Input Resolusi", f"1 × {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]}")
    p2.metric("Output Kelas", f"{len(EMOTION_CLASSES)} Kelas")
    p3.metric("Total Parameter", f"{params['total_parameters']:,}")
    p4.metric("Trainable Parameter", f"{params['trainable_parameters']:,}")

    arch_rows = [
        {
            "Tahap / Layer": "Input Layer",
            "Konfigurasi Filter / Unit": "Grayscale Image Tensor",
            "Aktivasi & Regularisasi": "Normalize mean=0.5, std=0.5",
            "Dimensi Output": "(B, 1, 48, 48)",
        },
        {
            "Tahap / Layer": "ConvBlock 1",
            "Konfigurasi Filter / Unit": "2× Conv2d(32, 3×3, pad=1) + MaxPool(2×2)",
            "Aktivasi & Regularisasi": "BatchNorm2d + ReLU + Dropout2d(0.15)",
            "Dimensi Output": "(B, 32, 24, 24)",
        },
        {
            "Tahap / Layer": "ConvBlock 2",
            "Konfigurasi Filter / Unit": "2× Conv2d(64, 3×3, pad=1) + MaxPool(2×2)",
            "Aktivasi & Regularisasi": "BatchNorm2d + ReLU + Dropout2d(0.20)",
            "Dimensi Output": "(B, 64, 12, 12)",
        },
        {
            "Tahap / Layer": "ConvBlock 3",
            "Konfigurasi Filter / Unit": "2× Conv2d(128, 3×3, pad=1) + MaxPool(2×2)",
            "Aktivasi & Regularisasi": "BatchNorm2d + ReLU + Dropout2d(0.25)",
            "Dimensi Output": "(B, 128, 6, 6)",
        },
        {
            "Tahap / Layer": "Conv Layer 4 + Adaptive Pool",
            "Konfigurasi Filter / Unit": "Conv2d(256, 3×3, pad=1) + AdaptiveAvgPool2d(3×3)",
            "Aktivasi & Regularisasi": "BatchNorm2d + ReLU + Dropout2d(0.25)",
            "Dimensi Output": "(B, 256, 3, 3)",
        },
        {
            "Tahap / Layer": "Fully Connected (Classifier)",
            "Konfigurasi Filter / Unit": "Flatten(2304) -> Linear(2304, 256) -> Linear(256, 7)",
            "Aktivasi & Regularisasi": "BatchNorm1d + ReLU + Dropout(0.40)",
            "Dimensi Output": "(B, 7) Logits",
        },
    ]
    st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

    st.caption(
        f"Konfigurasi Default Training: `EPOCHS = {EPOCHS}`, `BATCH_SIZE = {BATCH_SIZE}`, "
        f"`LEARNING_RATE = {LEARNING_RATE}` (Adam Optimizer + CrossEntropyLoss + ReduceLROnPlateau + EarlyStopping)."
    )

    st.markdown("---")

    st.subheader("5. Cara Kerja Sistem End-to-End")
    st.markdown(
        """
        1. **Akuisisi Citra**: Sistem menangkap frame video dari webcam secara real-time atau menerima unggahan file gambar dari pengguna.
        2. **Deteksi Wajah (Haar Cascade)**: Frame dikonversi ke grayscale dan dipindai menggunakan OpenCV `haarcascade_frontalface_default.xml` untuk menemukan koordinat kotak pembatas `(x, y, w, h)` setiap wajah (mendukung banyak wajah dalam satu frame). Area yang lebih kecil dari `40 × 40` piksel diabaikan untuk mencegah false positive.
        3. **Cropping & Preprocessing**: Setiap area wajah dipotong (crop), diubah ukurannya menjadi `48 × 48` piksel grayscale, dan dinormalisasi menjadi tensor `(1, 1, 48, 48)` yang identik dengan pipeline training.
        4. **Inferensi CNN & Softmax**: Tensor dimasukkan ke model `EmotionCNN` terbaik (`best_model.pth`). Output logits dikonversi menjadi distribusi probabilitas menggunakan fungsi **Softmax**.
        5. **Visualisasi & Pencatatan Riwayat**: Kotak pembatas, nama ekspresi, dan skor confidence digambar pada frame. Hasil deteksi yang memenuhi ambang batas disimpan ke database lokal **SQLite** untuk keperluan analitik dan ekspor CSV.
        """
    )
