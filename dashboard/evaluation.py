"""
Halaman D: Model Evaluation.
Menampilkan hasil evaluasi aktual dari model CNN pada data testing FER2013:
- Accuracy, Precision, Recall, dan F1-Score.
- Confusion Matrix.
- Grafik Training vs Validation Loss & Accuracy.
- Tabel Classification Report setiap kategori ekspresi beserta analisis otomatis.
- Tombol untuk menjalankan evaluasi ulang secara langsung jika model & dataset tersedia.
"""

import pandas as pd
import streamlit as st

from config.settings import (
    BEST_MODEL_PATH,
    FER2013_DIR,
    LOSS_GRAPH_PATH,
    ACCURACY_GRAPH_PATH,
    CONFUSION_MATRIX_PATH,
    CLASSIFICATION_REPORT_TXT,
    EMOTION_DISPLAY_NAMES,
)
from training.evaluate import load_evaluation_metrics, evaluate_model
from training.utils import load_training_history


def render_evaluation_page() -> None:
    """Merender halaman evaluasi model dan grafik riwayat training."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Model Evaluation & Training Performance</h1>
            <p>Metrik evaluasi aktual pada data Testing FER2013 serta kurva pembelajaran Training dan Validation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_evaluation_metrics()
    history = load_training_history()

    top_col1, top_col2 = st.columns([3.0, 1.0])
    with top_col1:
        st.write(
            "Seluruh metrik di bawah ini dihitung secara aktual dari data testing (`data/fer2013/test`) "
            "yang tidak pernah digunakan selama proses training."
        )
    with top_col2:
        if st.button("🔄 Jalankan Evaluasi Sekarang", use_container_width=True):
            if not BEST_MODEL_PATH.exists():
                st.error("Model `models/best_model.pth` belum ditemukan. Jalankan training terlebih dahulu.")
            else:
                with st.spinner("Sedang mengevaluasi model pada data testing..."):
                    res = evaluate_model(dataset_root=FER2013_DIR, model_path=BEST_MODEL_PATH)
                if res.get("status") == "completed":
                    st.success("Evaluasi berhasil diperbarui!")
                    st.rerun()
                else:
                    st.warning(res.get("message", "Evaluasi belum dapat dijalankan."))

    # 1. Metrik Utama Evaluasi Data Testing
    if metrics is None:
        st.info(
            "**Data hasil evaluasi (`results/reports/evaluation_metrics.json`) belum tersedia.**\n\n"
            "Setelah menyelesaikan proses training, jalankan perintah berikut di terminal:\n"
            "```powershell\npython -m training.evaluate\n```\n"
            "atau klik tombol **Jalankan Evaluasi Sekarang** di pojok kanan atas."
        )
    else:
        st.subheader("1. Metrik Utama pada Data Testing")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        m2.metric("Precision (Macro)", f"{metrics['precision_macro'] * 100:.2f}%")
        m3.metric("Recall (Macro)", f"{metrics['recall_macro'] * 100:.2f}%")
        m4.metric("F1-Score (Macro)", f"{metrics['f1_macro'] * 100:.2f}%")
        m5.metric("Jumlah Sampel Uji", f"{metrics['test_samples']:,}")

        st.caption(
            f"Weighted Precision: **{metrics['precision_weighted']*100:.2f}%** | "
            f"Weighted Recall: **{metrics['recall_weighted']*100:.2f}%** | "
            f"Weighted F1-Score: **{metrics['f1_weighted']*100:.2f}%** | "
            f"Epoch Model Terbaik: **{metrics.get('best_epoch', '-')}**"
        )

        st.markdown("---")

        # 2. Confusion Matrix & Tabel Classification Report per Kategori
        cm_col, rep_col = st.columns([1.15, 1.25])

        with cm_col:
            st.subheader("2. Confusion Matrix")
            if CONFUSION_MATRIX_PATH.exists():
                st.image(
                    str(CONFUSION_MATRIX_PATH),
                    caption="Confusion Matrix pada Data Testing",
                    use_container_width=True,
                )
            else:
                st.warning("File gambar Confusion Matrix belum ditemukan.")

        with rep_col:
            st.subheader("3. Performa Setiap Kategori Ekspresi")
            per_cls = metrics.get("per_class", {})
            rows = []
            for cls_key, vals in per_cls.items():
                rows.append(
                    {
                        "Kategori Ekspresi": EMOTION_DISPLAY_NAMES.get(cls_key, cls_key.capitalize()),
                        "Precision (%)": round(vals["precision"] * 100, 2),
                        "Recall (%)": round(vals["recall"] * 100, 2),
                        "F1-Score (%)": round(vals["f1-score"] * 100, 2),
                        "Jumlah Sampel (Support)": int(vals["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            notes = metrics.get("analysis_notes", [])
            if notes:
                st.markdown("#### Analisis Hasil Evaluasi Aktual:")
                for note in notes:
                    st.markdown(f"- {note}")

        if CLASSIFICATION_REPORT_TXT.exists():
            with st.expander("📄 Lihat Classification Report Lengkap (Teks)"):
                st.code(CLASSIFICATION_REPORT_TXT.read_text(encoding="utf-8"), language="text")

    st.markdown("---")

    # 3. Grafik Riwayat Training & Validation
    st.subheader("4. Grafik Progres Training & Validation")
    if not LOSS_GRAPH_PATH.exists() and not ACCURACY_GRAPH_PATH.exists() and history is None:
        st.info(
            "Grafik riwayat training belum tersedia. Grafik akan otomatis dibuat pada folder "
            "`results/graphs/` saat Anda menjalankan `python -m training.train`."
        )
    else:
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            if LOSS_GRAPH_PATH.exists():
                st.image(
                    str(LOSS_GRAPH_PATH),
                    caption="Kurva Training Loss vs Validation Loss",
                    use_container_width=True,
                )
        with g_col2:
            if ACCURACY_GRAPH_PATH.exists():
                st.image(
                    str(ACCURACY_GRAPH_PATH),
                    caption="Kurva Training Accuracy vs Validation Accuracy",
                    use_container_width=True,
                )

        if history is not None:
            with st.expander("📊 Lihat Tabel Riwayat Training per Epoch"):
                df_hist = pd.DataFrame(history)
                st.dataframe(df_hist, use_container_width=True, hide_index=True)
