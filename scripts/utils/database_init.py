"""数据库初始化"""
from __future__ import annotations
import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def init_database(db_path: str = ""):
    if not db_path:
        db_path = str(_PROJECT_ROOT / "sqlite" / "pneumonia_db.sqlite")
    """初始化数据库"""
    Path(db_path).parent.mkdir(exist_ok=True, parents=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 用户表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 分析记录表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analysis_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            patient_name TEXT,
            patient_age TEXT,
            patient_gender TEXT,
            symptoms TEXT,
            symptom_duration TEXT,
            medical_history TEXT,
            image_path TEXT,
            original_image_blob BLOB,
            marked_image_blob BLOB,
            comparison_image_blob BLOB,
            detection_results TEXT,
            report TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    for col_name in ("original_image_blob", "marked_image_blob", "comparison_image_blob"):
        try:
            cursor.execute(f"ALTER TABLE analysis_records ADD COLUMN {col_name} BLOB")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise
    
    # 对话历史表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chat_histories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            record_id INTEGER,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id),
            FOREIGN KEY(record_id) REFERENCES analysis_records(id)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("数据库初始化成功！")


def hash_password(password: str) -> str:
    """密码哈希"""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, password_hash: str) -> bool:
    """验证密码"""
    return hash_password(password) == password_hash


if __name__ == "__main__":
    init_database()
