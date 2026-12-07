"""SQLite layer: schema v2 + helpers. Idempotent, WAL, batch-friendly."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import config as cfg

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT    NOT NULL UNIQUE,
    filename        TEXT,
    ext             TEXT,
    file_hash       TEXT,
    file_size       INTEGER,
    mtime           REAL,
    width           INTEGER,
    height          INTEGER,
    phash           TEXT,
    is_dup          INTEGER NOT NULL DEFAULT 0,
    dup_of          INTEGER,
    shot_time       TEXT,
    gps_lat         REAL,
    gps_lon         REAL,
    camera          TEXT,
    orientation     INTEGER,
    quality_score   REAL,
    thumb_path      TEXT,
    processed_stage INTEGER NOT NULL DEFAULT 0,
    scene_emb       BLOB,
    image_uid       TEXT,
    person_id       INTEGER,
    person_score    REAL,
    has_person      INTEGER,
    error           TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT
);

CREATE TABLE IF NOT EXISTS faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id    INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    bbox        TEXT,
    kps         TEXT,
    det_score   REAL,
    face_size   REAL,
    embedding   BLOB,
    age         INTEGER,
    gender      TEXT,
    cluster_id  INTEGER,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS persons (
    cluster_id   INTEGER PRIMARY KEY,
    name         TEXT    NOT NULL DEFAULT '',
    rep_face_id  INTEGER,
    face_count   INTEGER NOT NULL DEFAULT 0,
    centroid     BLOB,
    updated_at   TEXT
);

CREATE INDEX IF NOT EXISTS idx_photos_stage  ON photos(processed_stage);
CREATE INDEX IF NOT EXISTS idx_photos_phash  ON photos(phash);
CREATE INDEX IF NOT EXISTS idx_photos_fhash  ON photos(file_hash);
CREATE INDEX IF NOT EXISTS idx_faces_photo   ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);
"""

# 历史遗留的死列: 建表时预留, 但全仓库从无写入者与读取者。init_db 会把它们从
# 已有库中删除, 新建库的 SCHEMA 也不再包含它们。
DEAD_PHOTO_COLUMNS = ("objects", "tags", "embedding", "ocr_text", "ocr_done",
                      "vlm_desc")


def connect(db_path=None) -> sqlite3.Connection:
    # 显式转成 Path: 调用方常直接传字符串路径, 而下一行需要 .parent。
    db_path = Path(db_path) if db_path is not None else cfg.DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")       # 断电安全 + 读写不互斥
    conn.execute("PRAGMA foreign_keys=ON")        # 删照片级联删人脸
    conn.execute("PRAGMA synchronous=NORMAL")     # WAL 下的安全+速度平衡
    return conn


def init_db(conn: sqlite3.Connection | None = None) -> None:
    own = conn is None
    conn = conn or connect()
    conn.executescript(SCHEMA)
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(photos)")]
    new_cols = {"scene_emb": "BLOB", "image_uid": "TEXT", "person_id": "INTEGER",
                "person_score": "REAL", "has_person": "INTEGER"}
    for col, ctype in new_cols.items():
        if col not in cols:            # 旧库平滑迁移
            conn.execute(f"ALTER TABLE photos ADD COLUMN {col} {ctype}")
    # 精简历史库: 下列六列自建表起从未有写入者, 保留只会让 schema 宣称并不存在
    # 的功能, 误导接手者。photos.embedding 与人脸向量无关, 后者存于
    # faces.embedding, 故一并删除。SQLite 3.35 起支持 DROP COLUMN。
    for col in DEAD_PHOTO_COLUMNS:
        if col in cols:
            conn.execute(f"ALTER TABLE photos DROP COLUMN {col}")
    pcols = [r["name"] for r in conn.execute("PRAGMA table_info(persons)")]
    if "reviewed" not in pcols:
        conn.execute("ALTER TABLE persons "
                     "ADD COLUMN reviewed INTEGER NOT NULL DEFAULT 0")
    # 可迁移 id = 内容寻址 (blake2b 前24位), 换库/移动文件不失效
    # (同内容精确重复的行共用同一 uid, 属预期语义; 去重由 is_dup 机制负责)
    conn.execute("UPDATE photos SET image_uid = 'i' || substr(file_hash, 1, 24) "
                 "WHERE image_uid IS NULL AND file_hash IS NOT NULL")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_uid ON photos(image_uid)")
    conn.commit()
    if own:
        conn.close()


def table_counts(conn: sqlite3.Connection) -> dict:
    q = "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    return {r["name"]: conn.execute(f"SELECT COUNT(*) FROM {r['name']}").fetchone()[0]
            for r in conn.execute(q)}


def stage_counts(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        "SELECT processed_stage, COUNT(*) FROM photos GROUP BY processed_stage"
    ).fetchall()
    return {r[0]: r[1] for r in rows}


if __name__ == "__main__":
    cfg.create_dirs()
    conn = connect()
    init_db(conn)
    print("DB ready:", cfg.DB_PATH)
    print("counts:", table_counts(conn))
    conn.close()
