"""
@File: world_model_game$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import logging
import asyncio
import json
import logging
import sqlite3
import uuid
import time
from datetime import datetime
from typing import Any, Dict, Optional, List
from pathlib import Path
import numpy as np

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from .world_model_base import WorldModelBase
from .transition_model import TransitionModel
from .state_model import StateSchema
from src.utils.reward_model import KPI_NAMES

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class GameWorldModel:
    """Concrete world model that buffers transitions to SQLite and maintains a
    graph representation via :class:`TransitionModel`.
    """
    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    LEDGER_TABLE = "kpi_ledger"

    def __init__(
        self,
        wm_base: WorldModelBase,
        *,
        db_path: str | Path | None = None,
        flush_threshold: int = 20,
    ) -> None:
        self._latest_kpi = [0.0] * len(KPI_NAMES)
        self.wm: WorldModelBase = wm_base
        self.flush_threshold: int = max(1, flush_threshold)

        # ――― initialise SQLite ledger ―――
        db_path = db_path or Path.cwd() / f"{self.wm._pref('game_ledger')}.sqlite3"
        self._sql = sqlite3.connect(str(db_path))
        self._ensure_schema()

        self._buffer: List[tuple] = []
        self.env = None

        logger.info("GameWorldModel initialised | ledger=%s", db_path)

    # ------------------------------------------------------------------ #
    # Attribute delegation                                               #
    # ------------------------------------------------------------------ #
    def __getattr__(self, item: str):
        """Delegate unknown attributes to the wrapped *WorldModelBase*."""
        if hasattr(self.wm, item):
            return getattr(self.wm, item)

        raise AttributeError(
            f"{type(self).__name__!s} object has no attribute {item!r}")

    # ------------------------------------------------------------------ #
    # SQLite schema helpers                                              #
    # ------------------------------------------------------------------ #
    def _ensure_schema(self) -> None:
        """Create the KPI ledger table if it does not yet exist."""
        cur = self._sql.cursor()
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.LEDGER_TABLE} (
                ts         TEXT    NOT NULL,
                state_id   TEXT,
                joint_act  TEXT,
                reward     TEXT,
                sigma      TEXT,
                risk       TEXT
            )
            """
        )
        self._sql.commit()
        logger.debug("SQLite schema ensured | table=%s", self.LEDGER_TABLE)

    # ------------------------------------------------------------------ #
    # Public API                                                         #
    # ------------------------------------------------------------------ #
    async def export_current_state(self) -> Dict[str, Any]:
        """Return a minimal snapshot of the current world‑state.

        Override this method if your simulator provides a richer state
        representation. The default implementation merely extracts an *id* from
        :pyattr:`state_model.state.meta`.
        """
        st = self.wm.state_model.state
        zero_vec = [0.0] * len(KPI_NAMES)
        return {
            "id": st.meta.get("task_id", "unknown"),
            "kpi": self._latest_kpi,
        }

    async def record_game_transition(
        self,
        src_state: Dict[str, Any],
        joint_action: Dict[str, Dict],
        reward_vec: Dict[str, float],
        kpi_map: Dict[str, List[float]],
        sigma_snapshot: Dict[str, np.ndarray],
        risk_metrics: Optional[Dict[str, float]] = None,
        target_state: Dict[str, Any] = None,
        *,
        full_mode: bool = False,
    ) -> None:
        """Record a single joint transition.

        The method (1) forwards the transition to the wrapped
        :class:`TransitionModel` and (2) buffers a compact entry for the local
        SQLite KPI ledger.

        """
        self._latest_kpi = kpi_map

        try:
            self.wm.state_model.record_kpi_batch(kpi_map)
        except AttributeError:
            logger.warning("StateModel lacks record_kpi_batch() – skipped.")

        timestamp = time.time()
        # 1) TransitionModel ──────────────────────────────────────────── #
        try:
            src_obj = StateSchema.model_validate(src_state)
            if target_state is None:
                target_obj = src_obj
            else:
                target_obj = StateSchema.model_validate(target_state)

            self.wm.transition_model.record_transition(
                source_state=src_obj,
                action=json.dumps(joint_action, ensure_ascii=False),
                target_state=target_obj,
                probability=1.0,
                reward=float(np.mean(list(reward_vec.values()))),
                full_mode=full_mode,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("TransitionModel recording failed: %s", exc)

        # 2) KPI ledger buffer ────────────────────────────────────────── #
        self._buffer.append(
            (
                timestamp,
                src_state.get("id", "unknown"),
                json.dumps(joint_action, ensure_ascii=False),
                json.dumps(reward_vec, ensure_ascii=False),
                json.dumps({k: v.tolist() for k, v in sigma_snapshot.items()}),
                json.dumps(risk_metrics or {}),
            )
        )

        kpi_payload = src_state.get("kpi", {})

        if len(self._buffer) >= self.flush_threshold:
            self.flush()

    def query_stats(self, *, rolling_k: int = 50) -> Dict[str, Any]:
        """Return a rolling mean and variance of aggregated rewards.

        Parameters
        ----------
        rolling_k:
            Number of most‑recent transitions to include in the window.

        Returns
        -------
        Dict[str, Any]
            ``{"mean": μ, "var": σ², "n": sample_size}``
        """
        cur = self._sql.cursor()
        cur.execute(
            f"""
            SELECT reward
            FROM   {self.LEDGER_TABLE}
            ORDER BY ts DESC
            LIMIT  ?
            """,
            (rolling_k,),
        )
        rows = [json.loads(r[0]) for r in cur.fetchall()]

        if not rows:
            return {"mean": 0.0, "var": 0.0, "n": 0}

        values = np.array([list(x.values()) for x in rows], dtype=float)
        return {
            "mean": float(values.mean()),
            "var": float(values.var()),
            "n": len(rows),
        }

    def fetch_recent_kpi(self, pid: str, k: int = 5) -> list[dict]:
        conn = sqlite3.connect(self.LEDGER_FILE)
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT round_id, move, kpi_json, reward
            FROM   {self.LEDGER_TABLE}
            WHERE  pid = ? ORDER BY round_id DESC LIMIT ?
            """,
            (pid, k)
        )
        rows = [
            {
                "round": r[0],
                "move": r[1],
                "kpi": json.loads(r[2]),
                "R": r[3],
            }
            for r in cur.fetchall()
        ]
        conn.close()
        return rows

    def flush(self) -> None:
        """Flush all buffered KPI entries to disk."""
        if not self._buffer:
            logger.debug("Flush requested but buffer was empty.")
            return

        cur = self._sql.cursor()
        cur.executemany(
            f"""
            INSERT INTO {self.LEDGER_TABLE}
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            self._buffer,
        )
        self._sql.commit()
        logger.debug("Ledger flushed | rows=%d", cur.rowcount)

        self._buffer.clear()

    def hyper_graph_edge_count(self) -> int:
        try:
            return self.transition_model.graph.number_of_edges()
        except AttributeError:
            # fallback for dict-based storage: len(edge list)
            return len(getattr(self.transition_model, "edges", []))

    async def close(self) -> None:
        """Flush pending entries and close underlying resources."""
        self.flush()
        await self.wm.close()
        self._sql.close()
        logger.info("GameWorldModel closed – resources released.")