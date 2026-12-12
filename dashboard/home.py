"""
Halaman A: Home / Dashboard Utama.
Menampilkan:
- Nama aplikasi & deskripsi singkat.
- Status ketersediaan model CNN (`best_model.pth`).
- Status kelengkapan dataset FER2013.
- Jumlah kategori ekspresi (7 kelas).
- Statistik hasil identifikasi beserta tabel riwayat, filter kategori, filter tanggal,
  tombol hapus riwayat, dan tombol ekspor CSV.
"""

from datetime import date, timedelta
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from config.settings import (
    BEST_MODEL_PATH,
    FER2013_DIR,
    EMOTION_CLASSES,
    EMOTION_DISPLAY_NAMES,
    EMOTION_COLORS_HEX,
    get_device,
)
from training.dataset import inspect_fer2013_dataset
from database.history import HistoryManager


def render_home_page() -> None:
    """Merender halaman utama (Home / Dashboard & Riwayat Klasifikasi)."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Real-Time Facial Expression Recognition</h1>
            <p>Implementasi Computer Vision Menggunakan Convolutional Neural Network (CNN) untuk Identifikasi Ekspresi Wajah Secara Real-Time</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Periksa status model, dataset, device, dan database
    model_exists = BEST_MODEL_PATH.exists()
    dataset_status = inspect_fer2013_dataset(FER2013_DIR, verify_images=False)
    history_mgr = HistoryManager()
    stats = history_mgr.get_category_statistics()
    device = get_device()

    # Baris 1: 4 Kartu Status Utama
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        badge = (
            '<span class="status-badge-ok">Tersedia (Siap)</span>'
            if model_exists
            else '<span class="status-badge-warn">Belum Dilatih</span>'
        )
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-card-title">Status Model CNN</div>
                <div class="metric-card-value">{"Best Model" if model_exists else "Belum Ada"}</div>
                <div class="metric-card-sub">{badge} | Device: {str(device).upper()}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        ds_ready = dataset_status["is_ready"]
        ds_badge = (
            '<span class="status-badge-ok">Lengkap</span>'
            if ds_ready
            else '<span class="status-badge-warn">Belum Lengkap</span>'
        )
        total_imgs = dataset_status["train_total"] + dataset_status["test_total"]
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-card-title">Status Dataset FER2013</div>
                <div class="metric-card-value">{total_imgs:,} Gambar</div>
                <div class="metric-card-sub">{ds_badge} (Train: {dataset_status["train_total"]:,} | Test: {dataset_status["test_total"]:,})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-card-title">Kategori Ekspresi</div>
                <div class="metric-card-value">{len(EMOTION_CLASSES)} Kelas</div>
                <div class="metric-card-sub">Standar Klasifikasi FER2013</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        dom_emo = stats["dominant_emotion"]
        dom_label = EMOTION_DISPLAY_NAMES.get(dom_emo, "-") if dom_emo else "Belum Ada Data"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-card-title">Total Riwayat Deteksi</div>
                <div class="metric-card-value">{stats["total_records"]:,}</div>
                <div class="metric-card-sub">Dominan: <b>{dom_label}</b> (Avg Conf: {stats["avg_confidence"]*100:.1f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not model_exists:
        st.warning(
            "**Model CNN (`models/best_model.pth`) belum tersedia.** "
            "Silakan siapkan dataset FER2013 di `data/fer2013/` lalu jalankan perintah "
            "`python -m training.train` melalui terminal untuk melatih dan menyimpan model terbaik."
        )

    st.markdown("---")

    # Bagian Statistik Kategori & Daftar 7 Kelas Ekspresi
    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        st.subheader("Statistik Hasil Identifikasi per Kategori")
        counts_dict = stats["counts_by_emotion"]
        if stats["total_records"] == 0:
            st.info(
                "Belum ada data riwayat identifikasi yang tercatat di database SQLite. "
                "Gunakan menu **Real-Time Detection** atau **Image Prediction** untuk mulai mengidentifikasi ekspresi wajah."
            )
        else:
            fig, ax = plt.subplots(figsize=(7, 3.8), dpi=110)
            labels = [c.capitalize() for c in EMOTION_CLASSES]
            values = [counts_dict.get(c, 0) for c in EMOTION_CLASSES]
            colors = [EMOTION_COLORS_HEX.get(c, "#3B82F6") for c in EMOTION_CLASSES]

            bars = ax.bar(labels, values, color=colors, edgecolor="#1E293B", linewidth=0.6)
            ax.set_ylabel("Jumlah Deteksi")
            ax.set_title("Distribusi Riwayat Ekspresi Wajah yang Terdeteksi", fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.4)

            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.annotate(
                        f"{int(h)}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with right_col:
        st.subheader("7 Kategori Ekspresi Wajah (FER2013)")
        cls_rows = []
        for idx, cls_key in enumerate(EMOTION_CLASSES):
            cls_rows.append(
                {
                    "Indeks": idx,
                    "Kode Kelas": cls_key,
                    "Nama Ekspresi": EMOTION_DISPLAY_NAMES[cls_key],
                    "Total Terdeteksi": counts_dict.get(cls_key, 0),
                }
            )
        st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Bagian Riwayat Hasil Identifikasi (SQLite) beserta Filter, Ekspor CSV, dan Hapus Riwayat
    st.subheader("Riwayat Hasil Identifikasi (Database SQLite)")

    f_col1, f_col2, f_col3 = st.columns([1.5, 1.0, 1.0])
    with f_col1:
        selected_emotions = st.multiselect(
            "Filter Kategori Ekspresi:",
            options=EMOTION_CLASSES,
            default=[],
            format_func=lambda x: EMOTION_DISPLAY_NAMES.get(x, x.capitalize()),
        )
    with f_col2:
        default_start = date.today() - timedelta(days=30)
        start_date_val = st.date_input("Dari Tanggal:", value=default_start)
    with f_col3:
        end_date_val = st.date_input("Sampai Tanggal:", value=date.today())

    df_history = history_mgr.get_history_dataframe(
        emotion_filter=selected_emotions if selected_emotions else None,
        start_date=start_date_val,
        end_date=end_date_val,
        limit=500,
    )

    act_col1, act_col2, _ = st.columns([1.0, 1.0, 2.0])
    with act_col1:
        csv_data = history_mgr.export_to_csv(
            emotion_filter=selected_emotions if selected_emotions else None,
            start_date=start_date_val,
            end_date=end_date_val,
        )
        st.download_button(
            label="📥 Ekspor Riwayat ke CSV",
            data=csv_data,
            file_name="riwayat_identifikasi_ekspresi.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with act_col2:
        if st.button("🗑️ Hapus Seluruh Riwayat", type="secondary", use_container_width=True):
            deleted = history_mgr.clear_history(delete_saved_faces=True)
            st.success(f"Berhasil menghapus {deleted} catatan riwayat dari database.")
            st.rerun()

    if df_history.empty:
        st.caption("Tidak ada data riwayat yang sesuai dengan filter saat ini.")
    else:
        display_df = df_history.copy()
        display_df["emotion"] = display_df["emotion"].apply(
            lambda k: EMOTION_DISPLAY_NAMES.get(str(k).lower(), str(k))
        )
        display_df["confidence"] = (display_df["confidence"] * 100.0).round(2).astype(str) + "%"
        display_df = display_df.rename(
            columns={
                "id": "ID",
                "timestamp": "Waktu Identifikasi",
                "emotion": "Kategori Ekspresi",
                "confidence": "Confidence Score",
                "face_count": "Jumlah Wajah",
                "source": "Sumber Input",
                "saved_image_path": "Path Gambar (Opsional)",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
