# Facial Expression AI — Real-Time Emotion Recognition with PyTorch CNN

![Facial Expression AI Banner](assets/banner.png)

[![CI](https://github.com/johanpaska/facial-expression-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/johanpaska/facial-expression-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite3-003B57?logo=sqlite&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end **Computer Vision & Deep Learning** system for real-time multi-face detection and **7-class facial expression recognition** using a custom **PyTorch Convolutional Neural Network (`EmotionCNN`)** trained on the **FER2013** dataset.

The project ships with both a **native OpenCV real-time webcam / CLI interface** and a **6-page interactive Streamlit web dashboard** backed by local **SQLite3** detection logging and CSV export.

---

## Key Features

- **Real-Time Multi-Face Detection & Classification** — Streams live video from a laptop or external USB webcam via OpenCV (`haarcascade_frontalface_default.xml`), detecting one or multiple faces per frame and rendering bounding boxes, emotion labels, and Softmax confidence scores in real time.
- **Custom PyTorch CNN (`EmotionCNN`)** — Built from scratch with automatic **CPU / NVIDIA CUDA GPU** acceleration, Batch Normalization, Dropout regularization, Early Stopping, and automatic checkpoint saving (`models/best_model.pth`).
- **6-Page Interactive Streamlit Dashboard (`app.py`)**:
  1. **Home / Overview** — Model & dataset health cards, detection distribution charts, searchable/filterable SQLite history table, history deletion, and CSV export.
  2. **Real-Time Detection** — Live browser-embedded webcam streaming with Start/Stop controls and Camera Snapshot mode.
  3. **Image Prediction** — Upload static images for multi-face detection with per-face 7-class probability bar charts and automatic full-image fallback for tightly cropped `48×48` faces.
  4. **Model Evaluation** — Displays test-set metrics (Accuracy, Precision, Recall, F1-Score), Confusion Matrix, and Loss/Accuracy training curves.
  5. **Dataset Information** — Automated FER2013 folder validation, class distribution summary, sample previews, and preprocessing overview.
  6. **About Project** — Architecture reference and pipeline walkthrough.
- **CLI Image Inference** — Run single-image predictions directly from the terminal (`main.py --image`) and export annotated results.
- **Modular & Tested Codebase** — Clean separation across `config/`, `models/`, `training/`, `detection/`, `dashboard/`, `database/`, and automated `pytest` unit tests.

---

## System Architecture

### 7 Emotion Classes (FER2013)

Class indices are kept strictly alphabetical across `config/settings.py` and `models/class_mapping.json`:

| Index | Label | Description |
| :---: | :--- | :--- |
| `0` | **Angry** | Furrowed brows, tense jaw |
| `1` | **Disgust** | Wrinkled nose, raised upper lip |
| `2` | **Fear** | Widened eyes, raised inner brows |
| `3` | **Happy** | Raised cheeks, smile |
| `4` | **Neutral** | Relaxed facial muscles |
| `5` | **Sad** | Drooping eyelids, lowered lip corners |
| `6` | **Surprise** | Raised eyebrows, open mouth |

### Custom CNN Architecture (`EmotionCNN`)

```mermaid
flowchart LR
    IN["Grayscale Input<br/>1×48×48 [-1, 1]"] --> B1["ConvBlock 1<br/>2×(Conv32 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout2d 0.15"]
    B1 --> B2["ConvBlock 2<br/>2×(Conv64 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout2d 0.20"]
    B2 --> B3["ConvBlock 3<br/>2×(Conv128 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout2d 0.25"]
    B3 --> B4["ConvLayer 4<br/>Conv256 3×3 + BN + ReLU<br/>AdaptiveAvgPool 3×3 + Dropout2d 0.25"]
    B4 --> FC["Flatten (2304)<br/>Linear 256 + BN1d + ReLU + Dropout 0.40<br/>Linear 7 (Logits)"]
```

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Deep Learning** | Python 3.12, PyTorch & Torchvision (CPU / CUDA) |
| **Computer Vision** | OpenCV (Haar Cascade & Real-Time Video), Pillow, NumPy |
| **Evaluation & Visualization** | Scikit-Learn, Pandas, Matplotlib, Seaborn |
| **Web Dashboard** | Streamlit + Custom CSS (`assets/style.css`) |
| **Local Storage** | SQLite3 (`database/db.py`, `database/history.py`) |
| **Testing** | Pytest (`tests/`) |

---

## Quick Start

### 1. Clone & Setup Virtual Environment

```bash
git clone https://github.com/johanpaska/facial-expression-ai.git
cd facial-expression-ai

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

> **Windows PowerShell Note:** If script execution is blocked, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` before activating `venv`.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the FER2013 Dataset

Download the official **FER2013** dataset from Kaggle:
- [https://www.kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)

Extract `train/` and `test/` into `data/fer2013/`:

```text
data/fer2013/
├── train/
│   ├── angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
└── test/
    ├── angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
```

The dataset loader (`inspect_fer2013_dataset`) automatically validates folder completeness, counts images per class, and skips corrupted files.

---

## Training, Evaluation & Inference

### Train the CNN Model

```bash
python -m training.train
```

With custom hyperparameters:

```bash
python -m training.train --epochs 30 --batch-size 64 --lr 0.001 --patience 7
```

Training automatically exports `models/best_model.pth`, `models/last_checkpoint.pth`, `models/class_mapping.json`, `results/training_history/history.{json,csv}`, and loss/accuracy curves under `results/graphs/`.

### Evaluate on the Test Set

```bash
python -m training.evaluate
```

Generates `results/reports/evaluation_metrics.json`, `classification_report.{txt,csv}`, and `results/graphs/confusion_matrix.png`.

### Run Real-Time Webcam Detection (Native OpenCV)

```bash
# Default webcam (press Q to quit)
python main.py

# Select external USB camera & custom confidence threshold
python main.py --camera 1 --threshold 0.40

# Predict emotion on a static image via CLI
python main.py --image path/to/photo.jpg --output results/annotated.jpg
```

### Launch the Interactive Streamlit Dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

### Run Automated Unit Tests

```bash
pytest -v
```

---

## Project Structure

```text
facial-expression-ai/
├── app.py                      # Streamlit 6-page dashboard entrypoint
├── main.py                     # OpenCV real-time webcam & CLI image predictor
├── requirements.txt            # Python 3.12 dependencies
├── config/
│   └── settings.py             # Paths, class labels, hyperparameters, CPU/CUDA device
├── data/
│   └── fer2013/                # Local FER2013 dataset directory (gitignored)
├── models/
│   ├── model.py                # EmotionCNN architecture & checkpoint helpers
│   └── class_mapping.json      # 7-class index-to-label mapping
├── training/
│   ├── train.py                # CLI training pipeline
│   ├── evaluate.py             # CLI test-set evaluation & reporting
│   ├── dataset.py              # Validation, stratified split, preprocessing & augmentation
│   └── utils.py                # EarlyStopping, history logging & plot generation
├── detection/
│   ├── face_detector.py        # Haar Cascade face detection, cropping & annotation
│   ├── emotion_predictor.py    # CNN inference & Softmax probabilities
│   └── webcam.py               # Real-time OpenCV webcam loop
├── dashboard/                  # 6 Streamlit pages (home, realtime, image_prediction, evaluation, dataset_info, about)
├── database/                   # SQLite3 schema, CRUD history, filters & CSV export
├── assets/                     # Custom Streamlit stylesheet
├── results/                    # Generated graphs, evaluation reports & training history
└── tests/                      # Unit tests (model, dataset, detection & SQLite)
```

---

## Limitations & Ethical Note

- **Lighting & Pose Sensitivity:** Haar Cascade face detection performs best on well-lit, frontal faces; extreme head angles or heavy occlusion may reduce detection accuracy.
- **Dataset Imbalance:** FER2013 contains significantly fewer `disgust` samples than `happy` or `neutral`, which can influence per-class recall.
- **Ethical Disclaimer:** Predictions represent statistical visual classifications of surface facial patterns — **not** clinical diagnoses or definitive assessments of a person's internal psychological state.

---

## References

1. Goodfellow, I. J., et al. (2013). *Challenges in representation learning: A report on three machine learning contests (FER2013)*. ICONIP.
2. Viola, P., & Jones, M. (2001). *Rapid object detection using a boosted cascade of simple features*. IEEE CVPR.
3. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS.
4. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.

---

## License

This project is open source and available under the [MIT License](LICENSE).
