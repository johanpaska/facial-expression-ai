"""
Halaman E: Dataset Information.
Menampilkan:
- Pemeriksaan otomatis kelengkapan dataset FER2013.
- Jumlah gambar pada Train dan Test set serta distribusi setiap kelas.
- Contoh gambar asli dari dataset untuk setiap kategori (jika dataset sudah ditempatkan).
- Informasi lengkap tahapan preprocessing dan augmentasi data.
"""

from PIL import Image
import pandas as pd
import streamlit as st

from config.settings import (
    FER2013_DIR,
    EMOTION_CLASSES,
    EMOTION_DISPLAY_NAMES,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    VALIDATION_SPLIT,
    ALLOWED_EXTENSIONS,
)
from training.dataset import inspect_fer2013_dataset
from training.utils import plot_dataset_distribution


def render_dataset_info_page() -> None:
    """Merender halaman informasi dataset FER2013 dan pipeline preprocessing."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Dataset Information & Preprocessing Pipeline</h1>
            <p>Inspeksi otomatis struktur dataset FER2013, distribusi kategori ekspresi, sampel gambar, dan tahapan preprocessing</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_btn1, col_btn2 = st.columns([3.0, 1.0])
    with col_btn1:
        st.write(f"**Lokasi Direktori Dataset:** `{FER2013_DIR}`")
    with col_btn2:
        verify_corrupted = st.checkbox(
            "Verifikasi Mendalam File Rusak",
            value=False,
            help="Jika dicentang, membuka dan memverifikasi setiap file gambar satu per satu.",
        )

    inspection = inspect_fer2013_dataset(
        dataset_root=FER2013_DIR,
        verify_images=verify_corrupted,
    )

    # Ringkasan angka
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status Dataset", "Lengkap & Siap" if inspection["is_ready"] else "Belum Lengkap")
    c2.metric("Total Gambar Train", f"{inspection['train_total']:,}")
    c3.metric("Total Gambar Test", f"{inspection['test_total']:,}")
    c4.metric(
        "Total Keseluruhan",
        f"{(inspection['train_total'] + inspection['test_total']):,}",
    )

    if not inspection["is_ready"]:
        st.warning("Dataset FER2013 belum lengkap atau belum ditempatkan pada folder proyek.")
        st.code(inspection["message"], language="text")
        if inspection["missing_folders"]:
            st.caption(
                f"Folder yang belum ditemukan ({len(inspection['missing_folders'])}): "
                + ", ".join(inspection["missing_folders"])
            )
    else:
        st.success(inspection["message"])

    if inspection["corrupted_files"]:
        st.error(
            f"Ditemukan {len(inspection['corrupted_files'])} file gambar yang rusak/tidak dapat dibaca. "
            "Sistem training akan melewati file tersebut secara otomatis."
        )

    st.markdown("---")

    # Distribusi setiap kelas
    st.subheader("1. Distribusi Jumlah Gambar per Kategori Ekspresi")
    dist_rows = []
    for cls_key in EMOTION_CLASSES:
        tr_cnt = inspection["train_distribution"].get(cls_key, 0)
        te_cnt = inspection["test_distribution"].get(cls_key, 0)
        est_val = int(round(tr_cnt * VALIDATION_SPLIT))
        est_train = max(0, tr_cnt - est_val)
        dist_rows.append(
            {
                "Kode Folder": cls_key,
                "Kategori Ekspresi": EMOTION_DISPLAY_NAMES[cls_key],
                "Folder train/ (Total)": tr_cnt,
                "├─ Subset Training (85%)": est_train,
                "└─ Subset Validation (15%)": est_val,
                "Folder test/ (Testing 100%)": te_cnt,
                "Total per Kelas": tr_cnt + te_cnt,
            }
        )

    df_dist = pd.DataFrame(dist_rows)
    st.dataframe(df_dist, use_container_width=True, hide_index=True)

    if inspection["train_total"] > 0 or inspection["test_total"] > 0:
        chart_path = plot_dataset_distribution(
            inspection["train_distribution"],
            inspection["test_distribution"],
        )
        if chart_path.exists():
            st.image(
                str(chart_path),
                caption="Visualisasi Distribusi Gambar per Kelas pada Train & Test Set",
                use_container_width=True,
            )

    st.markdown("---")

    # Contoh gambar dataset
    st.subheader("2. Contoh Sampel Gambar Dataset FER2013")
    if not inspection["is_ready"]:
        st.info(
            "Contoh gambar asli dari masing-masing kategori akan ditampilkan secara otomatis di sini "
            "setelah dataset FER2013 diekstrak ke dalam folder `data/fer2013/`."
        )
    else:
        sample_cols = st.columns(len(EMOTION_CLASSES))
        for idx, cls_key in enumerate(EMOTION_CLASSES):
            cls_folder = FER2013_DIR / "train" / cls_key
            sample_files = [
                p
                for p in sorted(cls_folder.iterdir())
                if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
            ]
            with sample_cols[idx]:
                if sample_files:
                    with Image.open(sample_files[0]) as img:
                        st.image(
                            img.convert("L"),
                            caption=f"{EMOTION_DISPLAY_NAMES[cls_key]}\n({img.size[0]}×{img.size[1]} px)",
                            use_container_width=True,
                        )
                else:
                    st.caption(f"{cls_key}: kosong")

    st.markdown("---")

    # Informasi Preprocessing & Augmentasi
    st.subheader("3. Pipeline Preprocessing & Augmentasi Data")
    p_col1, p_col2 = st.columns(2)

    with p_col1:
        st.markdown(
            f"""
            #### A. Tahapan Preprocessing Standar (Train, Val, Test & Inferensi)
            1. **Pembacaan Gambar**: Membaca gambar dari disk atau frame kamera menggunakan OpenCV / Pillow.
            2. **Konversi Grayscale**: Mengubah ruang warna menjadi 1-channel Grayscale (`L`).
            3. **Resize Resolusi**: Menyesuaikan ukuran citra wajah menjadi **{IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} piksel**.
            4. **Konversi Tensor**: Mengubah nilai piksel `[0, 255]` menjadi tensor PyTorch `float32` pada rentang `[0.0, 1.0]`.
            5. **Normalisasi**: Menormalisasi tensor dengan `mean={NORMALIZE_MEAN}` dan `std={NORMALIZE_STD}` sehingga berada pada rentang `[-1.0, 1.0]`.
            """
        )

    with p_col2:
        st.markdown(
            f"""
            #### B. Augmentasi Data & Pencegahan Data Leakage
            - **Khusus Data Training**:
              - `RandomHorizontalFlip(p=0.5)`
              - `RandomRotation(degrees=12)`
              - `RandomAffine(translate=(0.08, 0.08), scale=(0.92, 1.08))`
              - `ColorJitter(brightness=0.15, contrast=0.15)`
            - **Data Validation & Testing**:
              - **Tidak menggunakan augmentasi acak** agar evaluasi objektif dan konsisten.
              - Pembagian `train/` menjadi Training ({int((1-VALIDATION_SPLIT)*100)}%) dan Validation ({int(VALIDATION_SPLIT*100)}%) menggunakan **Stratified Split**.
              - Data `test/` terpisah sepenuhnya dan tidak pernah disentuh selama proses training.
            """
        )
