
import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "plantcare.db")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            image_bytes BLOB,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            date TEXT NOT NULL,
            status TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def add_analysis(image_name, image_bytes, disease,
                 confidence, date, status):

    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO analyses (
                image_name, image_bytes, disease,
                confidence, date, status
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            image_name,
            image_bytes,
            disease,
            confidence,
            date,
            status
        ))

        conn.commit()
    finally:
        conn.close()


def get_analyses():
    conn = sqlite3.connect(DB_PATH)

    try:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM analyses
            ORDER BY id DESC
        """)

        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def clear_analyses():
    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM analyses")
        conn.commit()
    finally:
        conn.close()
