"""
@File: test_shared_action_board$.py
@Author: 10045
@Date: 2025/7/31
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import asyncio
import pytest
from collections import defaultdict

# ========== Internal Application Modules ==========
from src.utils.shared_action_board import SharedActionBoard

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
PLAYERS = {"A", "B", "C"}
ACTIONS = {
    "A": {"move": 1},
    "B": {"move": 2},
    "C": {"move": 3},
}

# ===================================================================
#                             METHOD
# ===================================================================
@pytest.fixture
def board():
    return SharedActionBoard(poll_interval=0.01)

# ===================================================================
#                             MAIN
# ===================================================================
@pytest.mark.asyncio
async def test_publish_and_gather_success(board):
    round_id = 1

    async def _publisher(pid):
        await asyncio.sleep(0.02)
        await board.publish(round_id, pid, ACTIONS[pid])

    await asyncio.gather(*[_publisher(pid) for pid in PLAYERS])

    out = await board.gather(round_id, PLAYERS, timeout=1.0)
    assert out == ACTIONS

@pytest.mark.asyncio
async def test_gather_timeout(board):
    round_id = 2
    await board.publish(round_id, "A", ACTIONS["A"])

    with pytest.raises(TimeoutError):
        await board.gather(round_id, {"A", "B"}, timeout=0.05)

@pytest.mark.asyncio
async def test_concurrent_round_isolation(board):
    async def _round(rid, players):
        for pid in reversed(sorted(players)):
            await board.publish(rid, pid, {pid: rid})
        res = await board.gather(rid, players, timeout=0.5)
        assert set(res) == players
        for pid in players:
            assert res[pid] == {pid: rid}

    await asyncio.gather(
        _round(10, {"A", "B"}),
        _round(11, {"C"}),
    )

@pytest.mark.asyncio
async def test_publish_overwrite(board):
    round_id = 3

    await board.publish(round_id, "A", {"v": 1})
    await board.publish(round_id, "A", {"v": 2})
    await board.publish(round_id, "B", {"v": 3})

    res = await board.gather(round_id, {"A", "B"}, timeout=0.5)
    assert res["A"] == {"v": 2}
    assert res["B"] == {"v": 3}