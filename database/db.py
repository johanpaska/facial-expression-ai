"""
Modul koneksi database SQLite dan skema tabel untuk riwayat identifikasi ekspresi wajah.
Menggunakan pustaka bawaan Python `sqlite3` sehingga ringan dan dapat bekerja 100% offline.
"""

import sqlite3
from pathlib import Path
from typing import Optional

from config.settings import DB_PATH


CREATE_HISTORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS recognition_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    emotion TEXT NOT NULL,
    confidence REAL NOT NULL,
    face_count INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'webcam',
    saved_image_path TEXT DEFAULT NULL
);
"""

CREATE_INDEX_TIMESTAMP_SQL = """
CREATE INDEX IF NOT EXISTS idx_history_timestamp ON recognition_history (timestamp);
"""

CREATE_INDEX_EMOTION_SQL = """
CREATE INDEX IF NOT EXISTS idx_history_emotion ON recognition_history (emotion);
"""


def get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """
    Membuka koneksi ke database SQLite lokal dan mengatur row_factory agar hasil query
    dapat diakses seperti dictionary (`sqlite3.Row`).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> Path:
    """
    Membuat tabel `recognition_history` dan indeks pencarian jika belum tersedia.
    """
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_db_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(CREATE_HISTORY_TABLE_SQL)
        cursor.execute(CREATE_INDEX_TIMESTAMP_SQL)
        cursor.execute(CREATE_INDEX_EMOTION_SQL)
        conn.commit()
    finally:
        if conn is not None:
            conn.close()
    return db_path
