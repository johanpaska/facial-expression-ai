"""
Modul pengelolaan dataset FER2013 dan pipeline preprocessing.
Mendukung:
1. Pemeriksaan otomatis kelengkapan folder dataset (train/ dan test/ beserta 7 sub-folder ekspresi).
2. Validasi dan penanganan gambar yang rusak (corrupted/unreadable).
3. Perhitungan distribusi jumlah gambar per kategori.
4. Stratified split data training menjadi training dan validation tanpa data leakage.
5. Transformasi dan augmentasi menggunakan OpenCV dan Torchvision yang konsisten antara training & inferensi.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from config.settings import (
    FER2013_DIR,
    EMOTION_CLASSES,
    NUM_CLASSES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    ALLOWED_EXTENSIONS,
    BATCH_SIZE,
    VALIDATION_SPLIT,
    RANDOM_SEED,
)


def get_train_transforms() -> transforms.Compose:
    """
    Transformasi dan augmentasi untuk data training:
    - Grayscale (1 channel)
    - Resize 48x48
    - Random Horizontal Flip (p=0.5)
    - Random Rotation (-12 s/d +12 derajat)
    - Random Affine ringan (translasi & scaling)
    - ColorJitter untuk penyesuaian brightness & contrast secara wajar
    - ToTensor & Normalize([-1, 1])
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


def get_eval_transforms() -> transforms.Compose:
    """
    Transformasi standar untuk data validation, testing, dan inferensi (tanpa augmentasi acak):
    - Grayscale (1 channel)
    - Resize 48x48
    - ToTensor & Normalize([-1, 1])
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


def preprocess_face_array(face_img: np.ndarray) -> torch.Tensor:
    """
    Melakukan preprocessing pada potongan gambar wajah (numpy array BGR atau Grayscale)
    menggunakan OpenCV & Torchvision agar 100% identik dengan preprocessing evaluasi/training.

    Args:
        face_img: Array numpy gambar wajah (H, W, C) dalam format BGR/RGB atau (H, W) grayscale.

    Returns:
        Tensor berukuran (1, 1, 48, 48) siap dimasukkan ke model CNN.
    """
    if face_img is None or face_img.size == 0:
        raise ValueError("Potongan gambar wajah kosong atau tidak valid.")

    # 1. Konversi ke Grayscale jika masih berwarna (3/4 channel)
    if len(face_img.shape) == 3:
        if face_img.shape[2] == 3:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        elif face_img.shape[2] == 4:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGRA2GRAY)
        else:
            gray = face_img[:, :, 0]
    else:
        gray = face_img

    # 2. Resize ke 48 x 48 menggunakan OpenCV
    resized = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    # 3. Konversi ke PIL Image mode 'L' (8-bit grayscale) lalu gunakan eval_transforms
    pil_img = Image.fromarray(resized.astype(np.uint8), mode="L")
    eval_transform = get_eval_transforms()
    tensor = eval_transform(pil_img)  # (1, 48, 48)

    # Tambahkan dimensi batch -> (1, 1, 48, 48)
    return tensor.unsqueeze(0)


def is_valid_image(file_path: Path) -> bool:
    """
    Memvalidasi apakah file gambar utuh, tidak rusak (corrupted), dan memiliki ukuran piksel > 0.
    """
    if not file_path.is_file():
        return False
    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False

    try:
        with Image.open(file_path) as img:
            img.verify()
        # Buka ulang untuk memastikan data piksel dapat didekode
        with Image.open(file_path) as img:
            img.load()
            if img.size[0] <= 0 or img.size[1] <= 0:
                return False
        return True
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return False


def inspect_fer2013_dataset(
    dataset_root: Path = FER2013_DIR,
    verify_images: bool = False,
) -> Dict[str, Any]:
    """
    Memeriksa struktur folder dataset FER2013 secara menyeluruh, menghitung jumlah gambar
    setiap kategori pada train dan test, serta mendeteksi apabila ada folder yang hilang
    atau gambar yang rusak.

    Args:
        dataset_root: Path ke `data/fer2013`.
        verify_images: Jika True, memverifikasi integritas setiap file gambar satu per satu.

    Returns:
        Dictionary berisi status kelengkapan, jumlah gambar per kelas, daftar gambar rusak, dan instruksi.
    """
    train_root = dataset_root / "train"
    test_root = dataset_root / "test"

    status_report: Dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "exists": dataset_root.exists(),
        "train_exists": train_root.exists(),
        "test_exists": test_root.exists(),
        "missing_folders": [],
        "train_distribution": {cls: 0 for cls in EMOTION_CLASSES},
        "test_distribution": {cls: 0 for cls in EMOTION_CLASSES},
        "train_total": 0,
        "test_total": 0,
        "corrupted_files": [],
        "is_ready": False,
        "message": "",
    }

    for split_name, split_path, dist_key in [
        ("train", train_root, "train_distribution"),
        ("test", test_root, "test_distribution"),
    ]:
        if not split_path.exists():
            status_report["missing_folders"].append(f"{split_name}/")
            continue

        for cls_name in EMOTION_CLASSES:
            cls_dir = split_path / cls_name
            if not cls_dir.exists() or not cls_dir.is_dir():
                status_report["missing_folders"].append(f"{split_name}/{cls_name}/")
                continue

            valid_count = 0
            for item in cls_dir.iterdir():
                if item.is_file() and item.suffix.lower() in ALLOWED_EXTENSIONS:
                    if verify_images:
                        if is_valid_image(item):
                            valid_count += 1
                        else:
                            status_report["corrupted_files"].append(str(item))
                    else:
                        if item.stat().st_size > 0:
                            valid_count += 1
                        else:
                            status_report["corrupted_files"].append(str(item))

            status_report[dist_key][cls_name] = valid_count

    status_report["train_total"] = sum(status_report["train_distribution"].values())
    status_report["test_total"] = sum(status_report["test_distribution"].values())

    # Dataset dinyatakan siap jika seluruh folder tersedia dan terdapat minimal 1 gambar di setiap kelas
    has_all_folders = len(status_report["missing_folders"]) == 0
    all_train_populated = all(c > 0 for c in status_report["train_distribution"].values())
    all_test_populated = all(c > 0 for c in status_report["test_distribution"].values())

    status_report["is_ready"] = bool(
        has_all_folders and all_train_populated and all_test_populated
    )

    if status_report["is_ready"]:
        status_report["message"] = (
            f"Dataset FER2013 lengkap dan valid. "
            f"Total Train: {status_report['train_total']:,} gambar | "
            f"Total Test: {status_report['test_total']:,} gambar."
        )
    else:
        status_report["message"] = get_dataset_instructions(dataset_root)

    return status_report


def get_dataset_instructions(dataset_root: Path = FER2013_DIR) -> str:
    """Mengembalikan panduan lengkap cara mengunduh dan menempatkan dataset FER2013."""
    return (
        f"Dataset FER2013 belum lengkap atau belum ditemukan di `{dataset_root}`.\n\n"
        "CARA MENYIAPKAN DATASET FER2013:\n"
        "1. Kunjungi halaman Kaggle resmi: https://www.kaggle.com/datasets/msambare/fer2013\n"
        "2. Unduh file `archive.zip` dari Kaggle.\n"
        "3. Ekstrak isi `archive.zip` (yang berisi folder `train/` dan `test/`) ke dalam direktori:\n"
        f"   {dataset_root}\n"
        "4. Pastikan struktur akhir terlihat seperti berikut:\n"
        "   data/fer2013/train/{angry, disgust, fear, happy, neutral, sad, surprise}\n"
        "   data/fer2013/test/{angry, disgust, fear, happy, neutral, sad, surprise}"
    )


def collect_valid_samples(
    split_dir: Path,
    verify_every_image: bool = True,
) -> Tuple[List[Tuple[Path, int]], List[str]]:
    """
    Mengumpulkan daftar pasangan `(file_path, label_idx)` dari direktori `train/` atau `test/`.
    Secara otomatis melewati gambar yang rusak agar proses training tidak gagal di tengah jalan.
    """
    samples: List[Tuple[Path, int]] = []
    corrupted: List[str] = []

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Direktori dataset tidak ditemukan: {split_dir}\n\n{get_dataset_instructions(split_dir.parent)}"
        )

    for cls_name in EMOTION_CLASSES:
        cls_dir = split_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"Sub-folder kelas '{cls_name}' tidak ditemukan di: {cls_dir}\n\n"
                f"{get_dataset_instructions(split_dir.parent)}"
            )

        label_idx = CLASS_TO_IDX[cls_name]
        for file_path in sorted(cls_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            if verify_every_image:
                if is_valid_image(file_path):
                    samples.append((file_path, label_idx))
                else:
                    corrupted.append(str(file_path))
            else:
                if file_path.stat().st_size > 0:
                    samples.append((file_path, label_idx))
                else:
                    corrupted.append(str(file_path))

    return samples, corrupted


class FER2013Dataset(Dataset):
    """
    Custom PyTorch Dataset untuk FER2013 yang membaca daftar sampel `(Path, label_idx)`
    dan menangani pembacaan gambar secara aman dengan OpenCV / PIL.
    """

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform: Optional[transforms.Compose] = None,
    ):
        if len(samples) == 0:
            raise ValueError("Daftar sampel dataset kosong.")
        self.samples = samples
        self.transform = transform or get_eval_transforms()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]

        try:
            # Membaca gambar menggunakan OpenCV dalam mode Grayscale
            img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                # Fallback ke PIL jika path memiliki karakter khusus Unicode di Windows
                with Image.open(img_path) as pil_in:
                    pil_img = pil_in.convert("L")
            else:
                pil_img = Image.fromarray(img_gray, mode="L")
        except Exception as exc:
            raise RuntimeError(f"Gagal membaca file gambar '{img_path}': {exc}") from exc

        tensor_img = self.transform(pil_img)
        return tensor_img, label


def create_dataloaders(
    dataset_root: Path = FER2013_DIR,
    batch_size: int = BATCH_SIZE,
    val_split: float = VALIDATION_SPLIT,
    seed: int = RANDOM_SEED,
    num_workers: int = 0,
    verify_every_image: bool = True,
) -> Dict[str, Any]:
    """
    Membuat DataLoader untuk Training, Validation, dan Testing.

    Aturan Penting yang Diterapkan:
    - Data testing (`test/`) TIDAK PERNAH digunakan saat proses training maupun pemilihan model.
    - Data `train/` dibagi menjadi `train_subset` dan `val_subset` menggunakan Stratified Split
      berdasarkan label kelas sehingga proporsi ke-7 kelas sama persis dan bebas data leakage.
    - `train_subset` menggunakan `get_train_transforms()` (dengan augmentasi).
    - `val_subset` dan `test_dataset` menggunakan `get_eval_transforms()` (tanpa augmentasi acak).
    """
    train_dir = dataset_root / "train"
    test_dir = dataset_root / "test"

    all_train_samples, corrupted_train = collect_valid_samples(
        train_dir, verify_every_image=verify_every_image
    )
    test_samples, corrupted_test = collect_valid_samples(
        test_dir, verify_every_image=verify_every_image
    )

    if len(all_train_samples) < NUM_CLASSES * 2:
        raise ValueError(
            f"Jumlah gambar training ({len(all_train_samples)}) terlalu sedikit untuk stratified split."
        )

    labels = [label for _, label in all_train_samples]

    # Stratified split antara Training dan Validation dari folder train/
    train_samples, val_samples = train_test_split(
        all_train_samples,
        test_size=val_split,
        random_state=seed,
        stratify=labels,
    )

    train_dataset = FER2013Dataset(train_samples, transform=get_train_transforms())
    val_dataset = FER2013Dataset(val_samples, transform=get_eval_transforms())
    test_dataset = FER2013Dataset(test_samples, transform=get_eval_transforms())

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=len(train_dataset) > batch_size,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # Hitung distribusi masing-masing split untuk laporan transparansi
    def _count_split(sample_list: List[Tuple[Path, int]]) -> Dict[str, int]:
        counts = {cls_name: 0 for cls_name in EMOTION_CLASSES}
        for _, lbl in sample_list:
            counts[EMOTION_CLASSES[lbl]] += 1
        return counts

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "counts": {
            "train": _count_split(train_samples),
            "val": _count_split(val_samples),
            "test": _count_split(test_samples),
            "total_train": len(train_samples),
            "total_val": len(val_samples),
            "total_test": len(test_samples),
        },
        "corrupted_files": corrupted_train + corrupted_test,
    }
