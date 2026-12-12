"""
Konfigurasi global proyek Real-Time Facial Expression Recognition menggunakan CNN.
Berisi pengaturan path, parameter dataset, hyperparameter training, serta parameter deteksi wajah.
"""

from pathlib import Path
import torch

# ==========================================
# 1. DIREKTORI DAN PATH PROYEK
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
FER2013_DIR = DATA_DIR / "fer2013"
TRAIN_DIR = FER2013_DIR / "train"
TEST_DIR = FER2013_DIR / "test"

MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"
CHECKPOINT_MODEL_PATH = MODELS_DIR / "last_checkpoint.pth"
CLASS_MAPPING_PATH = MODELS_DIR / "class_mapping.json"

RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
REPORTS_DIR = RESULTS_DIR / "reports"
TRAINING_HISTORY_DIR = RESULTS_DIR / "training_history"
SAVED_FACES_DIR = RESULTS_DIR / "saved_faces"

TRAINING_HISTORY_JSON = TRAINING_HISTORY_DIR / "history.json"
TRAINING_HISTORY_CSV = TRAINING_HISTORY_DIR / "history.csv"
EVALUATION_METRICS_JSON = REPORTS_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_TXT = REPORTS_DIR / "classification_report.txt"
CLASSIFICATION_REPORT_CSV = REPORTS_DIR / "classification_report.csv"

LOSS_GRAPH_PATH = GRAPHS_DIR / "loss_curve.png"
ACCURACY_GRAPH_PATH = GRAPHS_DIR / "accuracy_curve.png"
CONFUSION_MATRIX_PATH = GRAPHS_DIR / "confusion_matrix.png"
DATASET_DISTRIBUTION_PATH = GRAPHS_DIR / "dataset_distribution.png"

DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "recognition_history.db"

ASSETS_DIR = BASE_DIR / "assets"
STYLE_CSS_PATH = ASSETS_DIR / "style.css"

# Pastikan direktori output penting selalu tersedia
for directory in [
    DATA_DIR,
    FER2013_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    GRAPHS_DIR,
    REPORTS_DIR,
    TRAINING_HISTORY_DIR,
    DATABASE_DIR,
    ASSETS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. KONFIGURASI KELAS EKSPRESI (FER2013)
# ==========================================
# Urutan abjad standar folder FER2013 agar 100% konsisten antara folder dataset,
# proses training, evaluasi, dan inferensi real-time.
EMOTION_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

NUM_CLASSES = len(EMOTION_CLASSES)

CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(EMOTION_CLASSES)}
IDX_TO_CLASS = {idx: cls_name for idx, cls_name in enumerate(EMOTION_CLASSES)}

# Label Bahasa Indonesia & tampilan UI untuk setiap kelas
EMOTION_DISPLAY_NAMES = {
    "angry": "Angry (Marah)",
    "disgust": "Disgust (Jijik)",
    "fear": "Fear (Takut)",
    "happy": "Happy (Senang)",
    "neutral": "Neutral (Netral)",
    "sad": "Sad (Sedih)",
    "surprise": "Surprise (Terkejut)",
}

# Warna BGR untuk OpenCV bounding box masing-masing ekspresi
EMOTION_COLORS_BGR = {
    "angry": (40, 40, 220),       # Merah
    "disgust": (40, 160, 100),    # Hijau Tua
    "fear": (180, 60, 150),       # Ungu
    "happy": (40, 200, 80),       # Hijau Cerah
    "neutral": (200, 180, 50),    # Biru Muda / Cyan
    "sad": (210, 110, 40),        # Biru
    "surprise": (30, 180, 245),   # Oranye / Kuning
}

# Warna Hex untuk visualisasi grafik & dashboard
EMOTION_COLORS_HEX = {
    "angry": "#DC2828",
    "disgust": "#64A028",
    "fear": "#963CB4",
    "happy": "#50C828",
    "neutral": "#32B4C8",
    "sad": "#286ED2",
    "surprise": "#F5B41E",
}


# ==========================================
# 3. KONFIGURASI PREPROCESSING & GAMBAR
# ==========================================
IMAGE_SIZE = (48, 48)
IMAGE_CHANNELS = 1  # Grayscale
NORMALIZE_MEAN = [0.5]
NORMALIZE_STD = [0.5]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==========================================
# 4. HYPERPARAMETER TRAINING & MODEL
# ==========================================
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
VALIDATION_SPLIT = 0.15
RANDOM_SEED = 42

EARLY_STOPPING_PATIENCE = 7
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_FACTOR = 0.5
DROPOUT_RATE = 0.4

# Otomatis memilih CUDA jika tersedia, jika tidak gunakan CPU
def get_device() -> torch.device:
    """Mengembalikan device komputasi PyTorch (CUDA jika tersedia, default CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 5. KONFIGURASI FACE DETECTION & WEBCAM
# ==========================================
DEFAULT_CAMERA_INDEX = 0
WEBCAM_FRAME_WIDTH = 640
WEBCAM_FRAME_HEIGHT = 480

# Parameter Haar Cascade
HAAR_SCALE_FACTOR = 1.15
HAAR_MIN_NEIGHBORS = 5
MIN_FACE_SIZE = (40, 40)  # Menghindari prediksi pada area wajah yang terlalu kecil

# Ambang batas confidence default
DEFAULT_CONFIDENCE_THRESHOLD = 0.35

# Opsi privasi penyimpanan potongan wajah secara permanen (default: False sesuai aturan)
SAVE_DETECTED_FACES_DEFAULT = False
