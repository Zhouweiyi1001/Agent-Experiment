# database.py
import sqlite3
from datetime import datetime

DB_NAME = "experiment_logs.db"

def init_db():
    """初始化数据库，创建日志表"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS interaction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            user_id TEXT,
            timestamp TEXT,
            action_type TEXT,
            content TEXT,
            is_hallucination INTEGER
        )
    ''')
    conn.commit()
    conn.close()

def log_interaction(session_id, user_id, action_type, content, is_hallucination=0):
    """记录一次交互行为"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    cursor.execute('''
        INSERT INTO interaction_logs (session_id, user_id, timestamp, action_type, content, is_hallucination)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (session_id, user_id, timestamp, action_type, content, is_hallucination))
    conn.commit()
    conn.close()

# 初始化数据库
init_db()
