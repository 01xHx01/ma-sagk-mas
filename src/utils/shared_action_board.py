"""
@File: shared_action_board$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio
import logging
from collections import defaultdict
from typing import Any, Dict

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class SharedActionBoard:
    """
    Shared action register within the coroutine:
    board[round_id][player_id] = action_dict
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, poll_interval: float = 0.05) -> None:
        self._board: Dict[int, Dict[str, Any]] = defaultdict(dict)
        self._lock = asyncio.Lock()
        self._poll = poll_interval

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    async def publish(self, round_id: int, player_id: str, action: Dict[str, Any]) -> None:
        async with self._lock:
            self._board[round_id][player_id] = action

    async def gather(
        self, round_id: int, expected_players: set[str], timeout: float | None = None
    ) -> Dict[str, Any]:
        """Block until all actions of the specified player are collected; optional timeout"""
        waited = 0.0
        while True:
            async with self._lock:
                if expected_players.issubset(self._board[round_id]):
                    return self._board.pop(round_id)
            await asyncio.sleep(self._poll)
            if timeout:
                waited += self._poll
                if waited > timeout:
                    async with self._lock:
                        self._board.pop(round_id, None)
                    raise TimeoutError(
                        f"Round {round_id} did not complete within {timeout}s"
                    )