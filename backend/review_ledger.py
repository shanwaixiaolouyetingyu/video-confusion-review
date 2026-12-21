"""纯本地个人薄弱点账本与 1/3/7 天遗忘曲线间隔复习（严格零人脸、零云端上传）。"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas import format_mmss

REVIEW_INTERVAL_DAYS = (1, 3, 7)


class LedgerRecordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_title: str = Field(..., min_length=1, max_length=160)
    segment_id: str = Field(..., min_length=1, max_length=96)
    segment_title: str = Field(..., min_length=1, max_length=160)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    reason: str = Field(default="", max_length=300)
    summary: str = Field(default="", max_length=800)


class LedgerReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool = True


def default_ledger_db_path() -> Path:
    custom = os.getenv("VCR_LEDGER_DB", "").strip()
    if custom:
        return Path(custom)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return Path(":memory:")
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / "VideoConfusionReview" / "review_ledger.db"


class ReviewLedger:
    """线程安全的本地 SQLite 薄弱点账本（按 1 天 → 3 天 → 7 天遗忘曲线推进掌握状态）。"""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._db_path = db_path or default_ledger_db_path()
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if str(self._db_path) == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            return self._mem_conn
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_file(self, conn: sqlite3.Connection) -> None:
        if conn is not self._mem_conn:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS weakness_ledger (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        course_title TEXT NOT NULL,
                        segment_id TEXT NOT NULL,
                        segment_title TEXT NOT NULL,
                        start_sec REAL NOT NULL,
                        end_sec REAL NOT NULL,
                        reason TEXT NOT NULL DEFAULT '',
                        summary TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        review_count INTEGER NOT NULL DEFAULT 0,
                        next_review_at REAL NOT NULL,
                        mastered INTEGER NOT NULL DEFAULT 0,
                        UNIQUE(course_title, segment_id)
                    )
                    """
                )
                conn.commit()
            finally:
                self._close_if_file(conn)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row, now_ts: float) -> dict:
        mastered = bool(row["mastered"])
        next_at = float(row["next_review_at"])
        due = (not mastered) and (now_ts >= next_at)
        days_left = max(0, int(round((next_at - now_ts) / 86400.0)))
        stage_idx = min(len(REVIEW_INTERVAL_DAYS), int(row["review_count"]))
        stage_label = "已掌握" if mastered else f"第 {stage_idx + 1} 轮复习 ({REVIEW_INTERVAL_DAYS[min(stage_idx, 2)]}天间隔)"
        return {
            "id": int(row["id"]),
            "course_title": row["course_title"],
            "segment_id": row["segment_id"],
            "segment_title": row["segment_title"],
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
            "formatted_time": format_mmss(float(row["start_sec"])),
            "reason": row["reason"],
            "summary": row["summary"],
            "created_at": float(row["created_at"]),
            "review_count": int(row["review_count"]),
            "next_review_at": next_at,
            "due_now": due,
            "days_until_review": 0 if due else days_left,
            "stage_label": stage_label,
            "mastered": mastered,
        }

    def record(self, req: LedgerRecordRequest, now_ts: Optional[float] = None) -> dict:
        now = time.time() if now_ts is None else float(now_ts)
        first_due = now + REVIEW_INTERVAL_DAYS[0] * 86400.0
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO weakness_ledger
                      (course_title, segment_id, segment_title, start_sec, end_sec, reason, summary, created_at, review_count, next_review_at, mastered)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0)
                    ON CONFLICT(course_title, segment_id) DO UPDATE SET
                      segment_title = excluded.segment_title,
                      start_sec = excluded.start_sec,
                      end_sec = excluded.end_sec,
                      reason = excluded.reason,
                      summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE weakness_ledger.summary END,
                      mastered = 0,
                      next_review_at = MIN(weakness_ledger.next_review_at, excluded.next_review_at)
                    """,
                    (
                        req.course_title.strip(),
                        req.segment_id.strip(),
                        req.segment_title.strip(),
                        req.start_sec,
                        req.end_sec,
                        req.reason.strip(),
                        req.summary.strip(),
                        now,
                        first_due,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM weakness_ledger WHERE course_title = ? AND segment_id = ?",
                    (req.course_title.strip(), req.segment_id.strip()),
                ).fetchone()
                return self._row_to_dict(row, now)
            finally:
                self._close_if_file(conn)

    def list_items(self, now_ts: Optional[float] = None) -> dict:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM weakness_ledger ORDER BY mastered ASC, next_review_at ASC, id DESC"
                ).fetchall()
                items = [self._row_to_dict(r, now) for r in rows]
                due_count = sum(1 for x in items if x["due_now"])
                mastered_count = sum(1 for x in items if x["mastered"])
                return {
                    "items": items,
                    "total": len(items),
                    "due_count": due_count,
                    "mastered_count": mastered_count,
                }
            finally:
                self._close_if_file(conn)

    def complete_review(self, entry_id: int, passed: bool = True, now_ts: Optional[float] = None) -> Optional[dict]:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM weakness_ledger WHERE id = ?", (entry_id,)).fetchone()
                if row is None:
                    return None
                if passed:
                    new_count = int(row["review_count"]) + 1
                    if new_count >= len(REVIEW_INTERVAL_DAYS):
                        mastered = 1
                        next_at = now + 30 * 86400.0
                    else:
                        mastered = 0
                        next_at = now + REVIEW_INTERVAL_DAYS[new_count] * 86400.0
                else:
                    new_count = 0
                    mastered = 0
                    next_at = now + REVIEW_INTERVAL_DAYS[0] * 86400.0
                conn.execute(
                    "UPDATE weakness_ledger SET review_count = ?, next_review_at = ?, mastered = ? WHERE id = ?",
                    (new_count, next_at, mastered, entry_id),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM weakness_ledger WHERE id = ?", (entry_id,)).fetchone()
                return self._row_to_dict(updated, now)
            finally:
                self._close_if_file(conn)

    def delete_item(self, entry_id: int) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM weakness_ledger WHERE id = ?", (entry_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                self._close_if_file(conn)
