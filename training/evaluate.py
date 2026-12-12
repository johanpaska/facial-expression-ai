"""
Sistem Evaluasi Model CNN menggunakan Data Testing (FER2013) yang tidak pernah digunakan saat training.
Dapat dijalankan melalui terminal dengan perintah:
    python -m training.evaluate

Metrik yang dihitung secara aktual:
1. Accuracy
2. Precision (Macro & Weighted & Per-Kelas)
3. Recall (Macro & Weighted & Per-Kelas)
4. F1-Score (Macro & Weighted & Per-Kelas)
5. Confusion Matrix
6. Classification Report & Analisis Otomatis Kategori Sulit
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from tqdm import tqdm

from config.settings import (
    FER2013_DIR,
    BEST_MODEL_PATH,
    BATCH_SIZE,
    EMOTION_CLASSES,
    EMOTION_DISPLAY_NAMES,
    EVALUATION_METRICS_JSON,
    CLASSIFICATION_REPORT_TXT,
    CLASSIFICATION_REPORT_CSV,
    CONFUSION_MATRIX_PATH,
    get_device,
)
from models.model import load_trained_model
from training.dataset import (
    inspect_fer2013_dataset,
    collect_valid_samples,
    FER2013Dataset,
    get_eval_transforms,
)
from training.utils import plot_confusion_matrix


def generate_Automated_analysis(
    per_class_metrics: Dict[str, Dict[str, float]],
    cm: np.ndarray,
    class_names: List[str] = EMOTION_CLASSES,
) -> List[str]:
    """
    Menghasilkan analisis berbasis data aktual dari hasil evaluasi model pada test set:
    - Mengidentifikasi ekspresi dengan performa tertinggi dan terendah berdasarkan F1-score.
    - Mengidentifikasi pasangan kelas yang paling sering tertukar berdasarkan Confusion Matrix.
    """
    notes: List[str] = []

    sorted_classes = sorted(
        class_names,
        key=lambda c: per_class_metrics.get(c, {}).get("f1-score", 0.0),
        reverse=True,
    )

    if sorted_classes:
        best_cls = sorted_classes[0]
        best_f1 = per_class_metrics[best_cls]["f1-score"] * 100
        notes.append(
            f"Kategori dengan tingkat pengenalan terbaik adalah '{EMOTION_DISPLAY_NAMES.get(best_cls, best_cls)}' "
            f"dengan F1-Score sebesar {best_f1:.2f}%."
        )

        hardest_classes = sorted_classes[-2:]
        for h_cls in reversed(hardest_classes):
            h_f1 = per_class_metrics[h_cls]["f1-score"] * 100
            h_rec = per_class_metrics[h_cls]["recall"] * 100
            support = int(per_class_metrics[h_cls]["support"])
            notes.append(
                f"Kategori '{EMOTION_DISPLAY_NAMES.get(h_cls, h_cls)}' memiliki tingkat kesulitan lebih tinggi "
                f"(F1-Score: {h_f1:.2f}%, Recall: {h_rec:.2f}%, Jumlah Sampel Uji: {support}). "
                "Hal ini dipengaruhi oleh kemiripan fitur visual antar-ekspresi atau ketidakseimbangan jumlah sampel pada FER2013."
            )

    # Cari pasangan salah klasifikasi tertinggi (off-diagonal pada confusion matrix)
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    if cm_off.sum() > 0:
        max_idx = np.unravel_index(np.argmax(cm_off), cm_off.shape)
        true_cls = class_names[max_idx[0]]
        pred_cls = class_names[max_idx[1]]
        count_mis = int(cm_off[max_idx])
        if count_mis > 0:
            notes.append(
                f"Berdasarkan Confusion Matrix, kesalahan klasifikasi tertinggi terjadi pada ekspresi "
                f"'{true_cls.capitalize()}' yang diprediksi sebagai '{pred_cls.capitalize()}' sebanyak {count_mis} sampel."
            )

    return notes


@torch.no_grad()
def evaluate_model(
    dataset_root: Path = FER2013_DIR,
    model_path: Path = BEST_MODEL_PATH,
    batch_size: int = BATCH_SIZE,
    metrics_json_path: Path = EVALUATION_METRICS_JSON,
    report_txt_path: Path = CLASSIFICATION_REPORT_TXT,
    report_csv_path: Path = CLASSIFICATION_REPORT_CSV,
    cm_plot_path: Path = CONFUSION_MATRIX_PATH,
) -> Dict[str, Any]:
    """
    Mengevaluasi model terbaik pada data testing (`data/fer2013/test`) dan menyimpan seluruh
    metrik, laporan klasifikasi, serta visualisasi Confusion Matrix.
    """
    device = get_device()
    print("=" * 70)
    print("EVALUASI MODEL CNN PADA DATA TESTING (FER2013)")
    print("=" * 70)

    if not model_path.exists():
        msg = (
            f"File model terlatih belum ditemukan di: {model_path}\n"
            "Jalankan `python -m training.train` terlebih dahulu sebelum melakukan evaluasi."
        )
        print(f"[PERINGATAN] {msg}")
        return {"status": "model_missing", "message": msg}

    inspection = inspect_fer2013_dataset(dataset_root=dataset_root, verify_images=False)
    test_dir = dataset_root / "test"
    if not test_dir.exists() or inspection["test_total"] == 0:
        msg = (
            f"Data testing belum ditemukan atau kosong di: {test_dir}\n"
            f"{inspection['message']}"
        )
        print(f"[PERINGATAN] {msg}")
        return {"status": "dataset_missing", "message": msg}

    # Muat model terlatih
    model, metadata = load_trained_model(checkpoint_path=model_path, device=device)
    print(f"Model Dimuat     : {model_path} (Epoch Terbaik: {metadata.get('epoch', '-')})")
    print(f"Device Evaluasi  : {device}")

    # Siapkan dataset & dataloader khusus testing
    test_samples, corrupted = collect_valid_samples(test_dir, verify_every_image=True)
    test_dataset = FER2013Dataset(test_samples, transform=get_eval_transforms())
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    print(f"Jumlah Sampel Uji: {len(test_dataset):,} gambar")
    if corrupted:
        print(f"Gambar Rusak Dilewati: {len(corrupted)}")

    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, labels in tqdm(test_loader, desc="Mengevaluasi Test Set"):
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, dim=1)

        all_preds.extend(predicted.cpu().numpy().tolist())
        all_targets.extend(labels.numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # Hitung metrik evaluasi aktual
    acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    precision_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    labels_indices = list(range(len(EMOTION_CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_indices)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_indices,
        target_names=EMOTION_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels_indices,
        target_names=EMOTION_CLASSES,
        digits=4,
        zero_division=0,
    )

    per_class_metrics: Dict[str, Dict[str, float]] = {}
    for cls_name in EMOTION_CLASSES:
        cls_info = report_dict.get(cls_name, {})
        per_class_metrics[cls_name] = {
            "precision": float(cls_info.get("precision", 0.0)),
            "recall": float(cls_info.get("recall", 0.0)),
            "f1-score": float(cls_info.get("f1-score", 0.0)),
            "support": int(cls_info.get("support", 0)),
        }

    analysis_notes = generate_Automated_analysis(per_class_metrics, cm, EMOTION_CLASSES)

    # Simpan visualisasi Confusion Matrix
    plot_confusion_matrix(cm, class_names=EMOTION_CLASSES, output_path=cm_plot_path)

    # Simpan laporan teks dan CSV
    report_txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("CLASSIFICATION REPORT - FER2013 TEST SET\n")
        f.write("=" * 60 + "\n")
        f.write(report_text + "\n\n")
        f.write("ANALISIS EVALUASI:\n")
        for note in analysis_notes:
            f.write(f"- {note}\n")

    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_csv(report_csv_path)

    evaluation_summary: Dict[str, Any] = {
        "status": "completed",
        "model_path": str(model_path),
        "best_epoch": metadata.get("epoch", 0),
        "test_samples": len(test_dataset),
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "analysis_notes": analysis_notes,
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2, ensure_ascii=False)

    print("\n" + "-" * 70)
    print("HASIL EVALUASI METRIK UTAMA:")
    print(f"  Accuracy           : {acc * 100:.2f}%")
    print(f"  Precision (Macro)  : {precision_macro * 100:.2f}% | (Weighted): {precision_weighted * 100:.2f}%")
    print(f"  Recall (Macro)     : {recall_macro * 100:.2f}% | (Weighted): {recall_weighted * 100:.2f}%")
    print(f"  F1-Score (Macro)   : {f1_macro * 100:.2f}% | (Weighted): {f1_weighted * 100:.2f}%")
    print("-" * 70)
    print("\nCLASSIFICATION REPORT PER KATEGORI:")
    print(report_text)
    print("ANALISIS HASIL EVALUASI:")
    for note in analysis_notes:
        print(f"  * {note}")
    print("=" * 70)

    return evaluation_summary


def load_evaluation_metrics(metrics_json_path: Path = EVALUATION_METRICS_JSON) -> Optional[Dict[str, Any]]:
    """Memuat hasil evaluasi tersimpan dari file JSON jika tersedia."""
    if not metrics_json_path.exists():
        return None
    with open(metrics_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi model CNN pada data testing FER2013.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(FER2013_DIR),
        help="Path menuju direktori dataset FER2013 (default: data/fer2013)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="Path menuju file model terbaik (.pth)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Ukuran batch saat evaluasi",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = evaluate_model(
        dataset_root=Path(args.data_dir),
        model_path=Path(args.model_path),
        batch_size=args.batch_size,
    )
    if result.get("status") != "completed":
        sys.exit(1)
