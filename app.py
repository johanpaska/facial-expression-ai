"""
Entry Point Aplikasi Dashboard Interaktif menggunakan Streamlit.
Dijalankan dengan perintah:
    streamlit run app.py
"""

import streamlit as st

from config.settings import (
    STYLE_CSS_PATH,
    BEST_MODEL_PATH,
    FER2013_DIR,
    get_device,
)
from training.dataset import inspect_fer2013_dataset
from dashboard.home import render_home_page
from dashboard.realtime import render_realtime_page
from dashboard.image_prediction import render_image_prediction_page
from dashboard.evaluation import render_evaluation_page
from dashboard.dataset_info import render_dataset_info_page
from dashboard.about import render_about_page


def load_custom_css() -> None:
    """Memuat file CSS kustom dari `assets/style.css` ke dalam aplikasi Streamlit."""
    if STYLE_CSS_PATH.exists():
        css_content = STYLE_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Facial Expression Recognition (CNN)",
        page_icon="🎭",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_custom_css()

    # Sidebar Navigation
    with st.sidebar:
        st.markdown("## 🎭 FER2013 CNN System")
        st.caption(
            "Implementasi Computer Vision Menggunakan CNN untuk Identifikasi Ekspresi Wajah Secara Real-Time"
        )
        st.markdown("---")

        menu_options = {
            "🏠 Home / Dashboard": "home",
            "📹 Real-Time Detection": "realtime",
            "🖼️ Image Prediction": "image",
            "📊 Model Evaluation": "evaluation",
            "🗂️ Dataset Information": "dataset",
            "ℹ️ About Project": "about",
        }

        selected_label = st.radio(
            "Navigasi Halaman:",
            options=list(menu_options.keys()),
            index=0,
        )
        active_page = menu_options[selected_label]

        # Jika berpindah keluar dari halaman realtime, pastikan loop streaming kamera dihentikan
        if active_page != "realtime" and st.session_state.get("webcam_streaming", False):
            st.session_state.webcam_streaming = False

        st.markdown("---")
        st.markdown("### Status Sistem")
        model_ready = BEST_MODEL_PATH.exists()
        ds_info = inspect_fer2013_dataset(FER2013_DIR, verify_images=False)
        device = get_device()

        st.write(f"- **Model CNN**: {'✅ Siap' if model_ready else '⚠️ Belum Ada'}")
        st.write(f"- **Dataset FER2013**: {'✅ Lengkap' if ds_info['is_ready'] else '⚠️ Belum Lengkap'}")
        st.write(f"- **Device Komputasi**: `{str(device).upper()}`")

        st.markdown("---")
        st.caption("Python 3.12 • PyTorch • OpenCV • Streamlit • SQLite")

    # Routing Halaman
    if active_page == "home":
        render_home_page()
    elif active_page == "realtime":
        render_realtime_page()
    elif active_page == "image":
        render_image_prediction_page()
    elif active_page == "evaluation":
        render_evaluation_page()
    elif active_page == "dataset":
        render_dataset_info_page()
    elif active_page == "about":
        render_about_page()


if __name__ == "__main__":
    main()
