from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from typing import Any, Literal, Optional

from .config import settings

logger = logging.getLogger("roadlabel.cache")

try:
    import redis  # type: ignore
except ImportError:
    redis = None  # type: ignore


class PredictionCache:
    """
    Two-tier prediction cache keyed by SHA-256 of image bytes + inference parameters.
    - Uses Redis when REDIS_URL is configured and reachable.
    - Falls back transparently to a local SQLite database so caching always works
      without Redis (including standalone Render deployments).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._redis_client: Any = None
        self._redis_ok = False
        self._sqlite_path = settings.cache_dir / "prediction_cache.sqlite3"
        self._init_sqlite()
        if settings.redis_url:
            self.refresh_redis_connection()

    def _init_sqlite(self) -> None:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_prediction_cache_exp ON prediction_cache (expires_at)"
            )
            conn.commit()

    def refresh_redis_connection(self) -> bool:
        if redis is None or not settings.redis_url:
            self._redis_ok = False
            self._redis_client = None
            return False
        try:
            client = redis.Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                decode_responses=True,
            )
            client.ping()
            self._redis_client = client
            self._redis_ok = True
            return True
        except Exception as exc:
            logger.debug("Redis unavailable (%s); using SQLite prediction cache.", exc)
            self._redis_client = None
            self._redis_ok = False
            return False

    @property
    def is_redis_connected(self) -> bool:
        if not settings.redis_url or not self._redis_ok or self._redis_client is None:
            return False
        try:
            self._redis_client.ping()
            return True
        except Exception:
            self._redis_ok = False
            return False

    @property
    def backend_name(self) -> Literal["redis", "sqlite_disk"]:
        return "redis" if self.is_redis_connected else "sqlite_disk"

    @staticmethod
    def build_key(
        image_sha256: str,
        *,
        model_tag: str,
        runtime: str,
        confidence_threshold: float,
        use_sam2: bool,
        enhance_low_light: bool,
    ) -> str:
        raw = (
            f"v1|{image_sha256}|{model_tag}|{runtime}|"
            f"{confidence_threshold:.3f}|sam2={int(use_sam2)}|clahe={int(enhance_low_light)}"
        )
        return "roadlabel:pred:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> Optional[dict[str, Any]]:
        if self.is_redis_connected and self._redis_client is not None:
            try:
                raw = self._redis_client.get(key)
                if raw:
                    return json.loads(raw)
            except Exception:
                self._redis_ok = False

        now = time.time()
        with self._lock, sqlite3.connect(self._sqlite_path) as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM prediction_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload_json, expires_at = row
            if expires_at < now:
                conn.execute("DELETE FROM prediction_cache WHERE cache_key = ?", (key,))
                conn.commit()
                return None
            return json.loads(payload_json)

    def set(self, key: str, payload: dict[str, Any], ttl_sec: Optional[int] = None) -> None:
        ttl = ttl_sec or settings.cache_ttl_sec
        serialized = json.dumps(payload, separators=(",", ":"))

        if self.is_redis_connected and self._redis_client is not None:
            try:
                self._redis_client.setex(key, ttl, serialized)
            except Exception:
                self._redis_ok = False

        now = time.time()
        with self._lock, sqlite3.connect(self._sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prediction_cache (cache_key, payload_json, expires_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, serialized, now + ttl, now),
            )
            conn.commit()

    def count_entries(self) -> int:
        if self.is_redis_connected and self._redis_client is not None:
            try:
                return sum(1 for _ in self._redis_client.scan_iter(match="roadlabel:pred:*", count=200))
            except Exception:
                self._redis_ok = False

        now = time.time()
        with self._lock, sqlite3.connect(self._sqlite_path) as conn:
            conn.execute("DELETE FROM prediction_cache WHERE expires_at < ?", (now,))
            row = conn.execute("SELECT COUNT(*) FROM prediction_cache").fetchone()
            conn.commit()
            return int(row[0]) if row else 0

    def clear(self) -> int:
        removed = 0
        if self.is_redis_connected and self._redis_client is not None:
            try:
                keys = list(self._redis_client.scan_iter(match="roadlabel:pred:*", count=500))
                if keys:
                    removed += int(self._redis_client.delete(*keys))
            except Exception:
                self._redis_ok = False

        with self._lock, sqlite3.connect(self._sqlite_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM prediction_cache").fetchone()
            sqlite_count = int(row[0]) if row else 0
            conn.execute("DELETE FROM prediction_cache")
            conn.commit()
            removed = max(removed, sqlite_count)

        return removed


prediction_cache = PredictionCache()
