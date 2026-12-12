"""
Modul CRUD dan analitik riwayat identifikasi ekspresi wajah (SQLite).
Menyediakan fitur:
- Pencatatan hasil identifikasi (waktu, kategori ekspresi, confidence score, jumlah wajah).
- Opsi penyimpanan potongan gambar wajah secara opsional (default: nonaktif demi privasi).
- Filter riwayat berdasarkan kategori ekspresi dan rentang tanggal.
- Perhitungan statistik distribusi kategori ekspresi.
- Penghapusan seluruh riwayat dan ekspor data ke format CSV.
"""

from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Any, Optional

import cv2
import numpy as np
import pandas as pd

from config.settings import (
    DB_PATH,
    SAVED_FACES_DIR,
    EMOTION_CLASSES,
    SAVE_DETECTED_FACES_DEFAULT,
)
from database.db import get_db_connection, init_db


class HistoryManager:
    """Mengelola penyimpanan dan kueri riwayat klasifikasi ekspresi wajah."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        init_db(self.db_path)

    def log_prediction(
        self,
        emotion: str,
        confidence: float,
        face_count: int = 1,
        source: str = "webcam",
        face_crop_bgr: Optional[np.ndarray] = None,
        save_face_image: bool = SAVE_DETECTED_FACES_DEFAULT,
        timestamp_str: Optional[str] = None,
    ) -> int:
        """
        Menyimpan satu entri hasil identifikasi ke dalam database SQLite.

        Args:
            emotion: Nama kelas ekspresi (mis. 'happy', 'neutral', dll).
            confidence: Skor probabilitas/confidence model (0.0 s/d 1.0).
            face_count: Jumlah wajah yang terdeteksi dalam frame/gambar saat itu.
            source: Sumber input ('webcam' atau 'image_upload').
            face_crop_bgr: Array gambar wajah jika opsi penyimpanan gambar diaktifkan.
            save_face_image: Default False. Jika True, menyimpan gambar wajah ke `results/saved_faces/`.
            timestamp_str: Waktu identifikasi dalam format 'YYYY-MM-DD HH:MM:SS' (otomatis jika None).

        Returns:
            ID baris (`lastrowid`) yang baru dimasukkan.
        """
        now_str = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        saved_img_path: Optional[str] = None

        if save_face_image and face_crop_bgr is not None and face_crop_bgr.size > 0:
            SAVED_FACES_DIR.mkdir(parents=True, exist_ok=True)
            safe_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            file_name = f"{safe_ts}_{emotion}.jpg"
            target_path = SAVED_FACES_DIR / file_name
            cv2.imwrite(str(target_path), face_crop_bgr)
            saved_img_path = str(target_path)

        conn = get_db_connection(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO recognition_history
                (timestamp, emotion, confidence, face_count, source, saved_image_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now_str,
                    emotion.lower().strip(),
                    round(float(confidence), 4),
                    int(face_count),
                    source,
                    saved_img_path,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
        finally:
            conn.close()

    def get_history(
        self,
        emotion_filter: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """
        Mengambil daftar riwayat identifikasi dengan dukungan filter kategori ekspresi
        dan rentang tanggal.
        """
        query = """
            SELECT id, timestamp, emotion, confidence, face_count, source, saved_image_path
            FROM recognition_history
            WHERE 1=1
        """
        params: List[Any] = []

        if emotion_filter:
            normalized = [e.lower().strip() for e in emotion_filter if e]
            if normalized:
                placeholders = ",".join("?" for _ in normalized)
                query += f" AND LOWER(emotion) IN ({placeholders})"
                params.extend(normalized)

        if start_date is not None:
            query += " AND date(timestamp) >= date(?)"
            params.append(start_date.strftime("%Y-%m-%d"))

        if end_date is not None:
            query += " AND date(timestamp) <= date(?)"
            params.append(end_date.strftime("%Y-%m-%d"))

        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        conn = get_db_connection(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_history_dataframe(
        self,
        emotion_filter: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Mengembalikan data riwayat sebagai pandas DataFrame untuk tabel dan ekspor CSV."""
        records = self.get_history(
            emotion_filter=emotion_filter,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )
        if not records:
            return pd.DataFrame(
                columns=[
                    "id",
                    "timestamp",
                    "emotion",
                    "confidence",
                    "face_count",
                    "source",
                    "saved_image_path",
                ]
            )
        return pd.DataFrame(records)

    def get_category_statistics(self) -> Dict[str, Any]:
        """
        Menghitung statistik hasil identifikasi:
        - Total deteksi tercatat
        - Jumlah deteksi untuk masing-masing dari 7 kategori ekspresi
        - Rata-rata confidence score keseluruhan
        - Kategori ekspresi yang paling sering muncul (dominan)
        """
        counts = {cls_name: 0 for cls_name in EMOTION_CLASSES}
        conn = get_db_connection(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT LOWER(emotion) AS emo, COUNT(*) AS cnt
                FROM recognition_history
                GROUP BY LOWER(emotion)
                """
            )
            for row in cursor.fetchall():
                emo = row["emo"]
                if emo in counts:
                    counts[emo] = int(row["cnt"])

            cursor.execute(
                """
                SELECT COUNT(*) AS total_records,
                       AVG(confidence) AS avg_confidence,
                       MAX(timestamp) AS last_timestamp
                FROM recognition_history
                """
            )
            summary_row = cursor.fetchone()
            total_records = int(summary_row["total_records"] or 0)
            avg_conf = float(summary_row["avg_confidence"] or 0.0)
            last_ts = summary_row["last_timestamp"]
        finally:
            conn.close()

        dominant_emotion = None
        if total_records > 0:
            dominant_emotion = max(counts.items(), key=lambda kv: kv[1])[0]

        return {
            "total_records": total_records,
            "avg_confidence": avg_conf,
            "dominant_emotion": dominant_emotion,
            "last_timestamp": last_ts,
            "counts_by_emotion": counts,
        }

    def clear_history(self, delete_saved_faces: bool = False) -> int:
        """
        Menghapus seluruh catatan riwayat dari database SQLite.
        Mengembalikan jumlah baris yang dihapus.
        """
        conn = get_db_connection(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS cnt FROM recognition_history")
            deleted_count = int(cursor.fetchone()["cnt"])
            cursor.execute("DELETE FROM recognition_history")
            conn.commit()
        finally:
            conn.close()

        if delete_saved_faces and SAVED_FACES_DIR.exists():
            for img_file in SAVED_FACES_DIR.glob("*.jpg"):
                try:
                    img_file.unlink()
                except OSError:
                    pass

        return deleted_count

    def export_to_csv(
        self,
        output_path: Optional[Path] = None,
        emotion_filter: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> str:
        """
        Mengekspor data riwayat yang difilter menjadi string CSV (dan menyimpannya ke file jika
        `output_path` diberikan).
        """
        df = self.get_history_dataframe(
            emotion_filter=emotion_filter,
            start_date=start_date,
            end_date=end_date,
            limit=10000,
        )
        csv_content = df.to_csv(index=False)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8", newline="") as f:
                f.write(csv_content)
        return csv_content
