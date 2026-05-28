"""数据库操作模块"""
from __future__ import annotations
import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Any
from scripts.utils.database_init import hash_password, verify_password

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = str(_PROJECT_ROOT / "sqlite" / "pneumonia_db.sqlite")


def get_connection():
    """获取数据库连接"""
    Path(DB_PATH).parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(DB_PATH)
    _ensure_analysis_image_columns(conn)
    return conn


def _ensure_analysis_image_columns(conn: sqlite3.Connection) -> None:
    """Keep existing databases compatible with image BLOB history downloads."""
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(analysis_records)")
        existing = {row[1] for row in cursor.fetchall()}
        for col_name in ("original_image_blob", "marked_image_blob", "comparison_image_blob"):
            if col_name not in existing:
                cursor.execute(f"ALTER TABLE analysis_records ADD COLUMN {col_name} BLOB")
        conn.commit()
    except sqlite3.OperationalError:
        # The table may not exist yet; database_init creates it before normal use.
        pass


def register_user(username: str, email: str, password: str) -> tuple[bool, str]:
    """注册用户"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        
        # 检查用户是否已存在
        cursor.execute("SELECT id FROM users WHERE username = ? OR email = ?", (username, email))
        if cursor.fetchone():
            return False, "用户名或邮箱已存在"
        
        password_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            (username, email, password_hash)
        )
        conn.commit()
        conn.close()
        return True, "注册成功！"
    except Exception as e:
        return False, f"注册失败：{str(e)}"


def login_user(username: str, password: str) -> tuple[Optional[int], Optional[str]]:
    """登录用户，返回用户ID和错误信息"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, password_hash FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()
        
        if row and verify_password(password, row[1]):
            return row[0], None
        else:
            return None, "用户名或密码错误"
    except Exception as e:
        return None, f"登录失败：{str(e)}"


def save_analysis_record(
    user_id: int,
    patient_name: str,
    patient_age: str,
    patient_gender: str,
    symptoms: str,
    symptom_duration: str,
    medical_history: str,
    image_path: str,
    detection_results: list,
    report: str,
    original_image_blob: bytes | None = None,
    marked_image_blob: bytes | None = None,
    comparison_image_blob: bytes | None = None,
) -> int:
    """保存分析记录，返回记录ID"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        
        results_json = json.dumps(detection_results, ensure_ascii=False)
        
        cursor.execute('''
            INSERT INTO analysis_records (
                user_id, patient_name, patient_age, patient_gender,
                symptoms, symptom_duration, medical_history,
                image_path, original_image_blob, marked_image_blob,
                comparison_image_blob, detection_results, report
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            user_id, patient_name, patient_age, patient_gender,
            symptoms, symptom_duration, medical_history,
            image_path, original_image_blob, marked_image_blob,
            comparison_image_blob, results_json, report
        ))
        
        record_id = int(cursor.lastrowid or -1)
        conn.commit()
        conn.close()
        return record_id
    except Exception as e:
        print(f"保存记录失败：{e}")
        return -1


def update_analysis_report(record_id: int, user_id: int, report: str) -> bool:
    """后台报告生成完成后回写报告正文。"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            '''
            UPDATE analysis_records
            SET report = ?
            WHERE id = ? AND user_id = ?
            ''',
            (report, record_id, user_id),
        )
        changed = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return changed
    except Exception as e:
        print(f"更新报告失败：{e}")
        return False


def get_user_records(user_id: int, limit: int = 50) -> list[dict]:
    """获取用户分析记录"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, patient_name, patient_age, patient_gender,
                   symptoms, created_at
            FROM analysis_records
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        ''', (user_id, limit))
        
        rows = cursor.fetchall()
        conn.close()
        
        records = []
        for row in rows:
            records.append({
                "id": row[0],
                "patient_name": row[1],
                "patient_age": row[2],
                "patient_gender": row[3],
                "symptoms": row[4],
                "created_at": row[5]
            })
        
        return records
    except Exception as e:
        print(f"获取记录失败：{e}")
        return []


def get_record_detail(record_id: int, user_id: int) -> Optional[dict]:
    """获取记录详情"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT patient_name, patient_age, patient_gender,
                   symptoms, symptom_duration, medical_history,
                   image_path, original_image_blob, marked_image_blob,
                   comparison_image_blob, detection_results, report,
                   created_at
            FROM analysis_records
            WHERE id = ? AND user_id = ?
        ''', (record_id, user_id))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                "patient_name": row[0],
                "patient_age": row[1],
                "patient_gender": row[2],
                "symptoms": row[3],
                "symptom_duration": row[4],
                "medical_history": row[5],
                "image_path": row[6],
                "original_image_blob": row[7],
                "marked_image_blob": row[8],
                "comparison_image_blob": row[9],
                "detection_results": json.loads(row[10]) if row[10] else [],
                "report": row[11],
                "created_at": row[12]
            }
        return None
    except Exception as e:
        print(f"获取详情失败：{e}")
        return None


def delete_analysis_record(record_id: int, user_id: int) -> tuple[bool, str]:
    """删除当前用户的一条分析记录，并同步删除关联聊天记录。"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM chat_histories WHERE record_id = ? AND user_id = ?",
            (record_id, user_id),
        )
        cursor.execute(
            "DELETE FROM analysis_records WHERE id = ? AND user_id = ?",
            (record_id, user_id),
        )
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        if deleted:
            return True, "删除成功"
        return False, "记录不存在或无权限删除"
    except Exception as e:
        return False, f"删除失败：{str(e)}"


def save_chat_history(
    user_id: int,
    record_id: Optional[int],
    role: str,
    content: str
) -> int:
    """保存对话历史"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO chat_histories (user_id, record_id, role, content)
            VALUES (?, ?, ?, ?)
        ''', (user_id, record_id, role, content))
        
        chat_id = int(cursor.lastrowid or -1)
        conn.commit()
        conn.close()
        return chat_id
    except Exception as e:
        print(f"保存对话失败：{e}")
        return -1


def get_chat_history(user_id: int, record_id: Optional[int] = None) -> list[dict]:
    """获取对话历史"""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        
        if record_id:
            cursor.execute('''
                SELECT role, content, created_at
                FROM chat_histories
                WHERE user_id = ? AND record_id = ?
                ORDER BY created_at
            ''', (user_id, record_id))
        else:
            cursor.execute('''
                SELECT role, content, created_at
                FROM chat_histories
                WHERE user_id = ?
                ORDER BY created_at
            ''', (user_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        history = []
        for row in rows:
            history.append({
                "role": row[0],
                "content": row[1],
                "timestamp": row[2]
            })
        
        return history
    except Exception as e:
        print(f"获取对话失败：{e}")
        return []
