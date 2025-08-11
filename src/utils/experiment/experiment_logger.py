"""
@File: experiment_logger$.py
@Author: 10045
@Date: 2025/7/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import json
import os
import time
import threading
import statistics as stats
from typing import Dict, Any, List, Optional, MutableMapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

# ========== Internal Application Modules ==========
from config import BASE_DIR

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
_LOGGER = logging.getLogger(__name__)

# ===================================================================
#                             CONSTANTS
# ===================================================================
_RESULTS_DIR: Path = BASE_DIR / "results"
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
_LLM_COST_PER_1K = 0.002
__all__ = [
    "MetricSnapshot",
    "ExperimentLogger",
]

# ===================================================================
#                             DATACLASS
# ===================================================================
@dataclass
class MetricSnapshot:
    """Holds raw samples and aggregated statistics for a single task."""

    # -------------------- raw time-series samples --------------------
    _cycle_times: List[float] = field(default_factory=list)
    _pred_match_scores: List[float] = field(default_factory=list)
    _memory_p_at_3: List[float] = field(default_factory=list)

    # ------------------------- aggregates ---------------------------
    success_rate: float = 0.0
    progress_rate: float = 0.0
    expected_step_accuracy: float = 0.0
    tool_grounding_accuracy: float = 0.0
    steps: int = 0
    tool_calls: int = 0
    latency_sec: float = 0.0
    token_usage: int = 0
    cost_usd: float = 0.0
    human_interventions: int = 0
    predicted_state_match: float = 0.0
    memory_p_at_3_mean: float = 0.0
    overrun_steps: int = 0

    # --------------------- incremental updates ----------------------
    def to_dict(self) -> Dict[str, Any]:
        scalars = {}
        for f in fields(self):
            if f.name.startswith("_"):
                continue
            v = getattr(self, f.name)

            if isinstance(v, (int, float, bool, str, type(None))):
                scalars[f.name] = v
        return scalars

    def tick_cycle(self, elapsed: float) -> None:
        self._cycle_times.append(float(elapsed))

    def tick_pred_match(self, similarity: float) -> None:
        self._pred_match_scores.append(float(similarity))

    def tick_memory(self, retrieved: List[str], gold: List[str]) -> None:
        if gold:
            hit = len(set(retrieved[:3]) & set(gold))
            prec = hit / min(3, len(retrieved))
            self._memory_p_at_3.append(prec)

    def tick_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        delta = prompt_tokens + completion_tokens
        self.token_usage += delta
        self.cost_usd += (delta / 1000) * _LLM_COST_PER_1K

    # ------------------------ finalisation -------------------------
    def finalise(self, *, result: str, planned_steps: int, actual_steps: int) -> None:
        self.success_rate = 1.0 if result == "success" else 0.0
        self.steps = actual_steps
        self.overrun_steps = max(0, actual_steps - planned_steps)
        self.progress_rate = (
            min(actual_steps, planned_steps) / planned_steps if planned_steps else 0.0
        )
        self.latency_sec = _safe_mean(self._cycle_times)
        self.predicted_state_match = _safe_mean(self._pred_match_scores)
        self.memory_p_at_3_mean = _safe_mean(self._memory_p_at_3)

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class ExperimentLogger:  # pylint: disable=too-many-public-methods
    """Thread‑safe experiment logger with incremental metric sampling."""

    _GLOBAL: Optional["ExperimentLogger"] = None

    # --------------------------- init ------------------------------
    def __init__(self, *, save_path: str | os.PathLike | None = None):
        if save_path is None:
            resolved = _RESULTS_DIR / "experiment_logs.jsonl"
        else:
            p = Path(save_path)
            resolved = (_RESULTS_DIR / p) if not p.is_absolute() else p

        self.save_path: Path = resolved
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

        self.logs: List[MutableMapping[str, Any]] = []
        self._lock = threading.Lock()

    # ----------------------- singleton API -------------------------
    @classmethod
    def instance(cls, **kwargs) -> "ExperimentLogger":
        if cls._GLOBAL is None:
            cls._GLOBAL = cls(**kwargs)
        return cls._GLOBAL

    # --------------------- task lifecycle API ----------------------
    def start_task(self, goal: str, *, task_id: Optional[str] = None) -> str:
        """Register a new task.

        Returns the *resolved* task_id so the caller can reference it.
        """
        task_id = task_id
        with self._lock:
            self.logs.append(
                {
                    "task_id": task_id,
                    "goal": goal,
                    "timestamp": time.time(),
                    "plan": {},
                    "reasoning_trace": [],
                    "actions": [],
                    "result": None,
                    "metrics": MetricSnapshot(),
                }
            )
        _LOGGER.debug("[ExperimentLogger] Task %s started.", task_id)
        return task_id

    def log_plan(self, task_id: str, planner: str, steps: List[Dict[str, Any]]) -> None:
        self._get_log(task_id)["plan"] = {"planner": planner, "steps": steps}

    def log_reasoning(self, task_id: str, reasoner: str, thought: str, decision: Any) -> None:
        self._get_log(task_id)["reasoning_trace"].append(
            {"reasoner": reasoner, "thought": thought, "decision": decision}
        )

    def log_action(
        self,
        task_id: str,
        action: str,
        params: Dict[str, Any],
        result: Dict[str, Any],
    ) -> None:
        log = self._get_log(task_id)
        log["actions"].append({"action": action, "params": params, "result": result})
        if result.get("used_tool"):
            log["metrics"].tool_calls += 1

    def log_result(self, task_id: str, success: bool) -> None:
        self._get_log(task_id)["result"] = "success" if success else "fail"

    # ----------------------- metric ticks --------------------------
    def tick_cycle_time(self, task_id: str) -> None:
        elapsed_sec = time.time() - self._get_log(task_id)["timestamp"]
        self._get_log(task_id)["metrics"].tick_cycle(elapsed_sec)

    def tick_pred_match(self, task_id: str, similarity: float) -> None:
        self._get_log(task_id)["metrics"].tick_pred_match(similarity)

    def tick_memory_p3(
        self, task_id: str, retrieved_ids: List[str], gold_ids: List[str]
    ) -> None:
        self._get_log(task_id)["metrics"].tick_memory(retrieved_ids, gold_ids)

    def tick_tokens(
        self, task_id: str, *, prompt_tokens: int, completion_tokens: int
    ) -> None:
        self._get_log(task_id)["metrics"].tick_tokens(prompt_tokens, completion_tokens)

    # --------------------- final aggregation ----------------------
    def finalise_metrics(self, task_id: str) -> None:
        log = self._get_log(task_id)
        m: MetricSnapshot = log["metrics"]
        planned_steps = len(log["plan"].get("steps", []))
        actual_steps = len(log["actions"])
        m.finalise(result=log["result"], planned_steps=planned_steps, actual_steps=actual_steps)
        _LOGGER.debug("[ExperimentLogger] Metrics finalised for %s: %s", task_id, asdict(m))

    # -------------------------- save ------------------------------
    def save(self, *, parquet: bool = False, incremental: bool = False) -> None:
        """Persist logs to disk.

        Parameters
        ----------
        parquet: bool, default False
            Also write a .parquet next to the JSONL (requires pandas/pyarrow).
        incremental: bool, default False
            If *True* only appends the most recent log; caller should invoke
            ``save()`` after every ``finalise_metrics``.
        """
        with self._lock:
            if incremental and self.logs:
                slice_ = [self.logs[-1]]
            else:
                slice_ = self.logs

            jsonl_ready = [{**l, "metrics": asdict(l["metrics"])} for l in slice_]

        mode = "a" if incremental else "w"
        tmp_path = self.save_path.with_suffix(".jsonl.tmp")

        with tmp_path.open(mode, encoding="utf-8") as fh:
            for line in jsonl_ready:
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")

        # atomically replace it (POSIX guarantees rename atomicity)
        if not incremental:
            tmp_path.replace(self.save_path)
        _LOGGER.info("[ExperimentLogger] Logs written to %s", self.save_path)

        if parquet:
            try:
                import pandas as pd  # pylint: disable=import-error

                df = pd.json_normalize(jsonl_ready)
                pq_path = self.save_path.with_suffix(".parquet")
                df.to_parquet(pq_path, index=False)
                _LOGGER.info("[ExperimentLogger] Parquet saved to %s", pq_path)
            except Exception as exc:  # pragma: no cover – optional feature
                _LOGGER.warning("[ExperimentLogger] Parquet export failed: %s", exc)

    # --------------------- internal helpers -----------------------
    def _get_log(self, task_id: str) -> MutableMapping[str, Any]:
        with self._lock:
            for log in self.logs:
                if log["task_id"] == task_id:
                    return log
        raise KeyError(f"Task ID {task_id} not found.")

# ===================================================================
#                         UTILITY FUNCTIONS
# ===================================================================

def _safe_mean(seq: List[float] | List[int]) -> float:  # noqa: D401
    """Return mean of *seq* or 0.0 if empty."""
    return round(stats.mean(seq), 4) if seq else 0.0
