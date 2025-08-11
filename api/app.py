"""
@File: app$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.services.game_service import GameService

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# -------- inject running leader agent -----
# 先假设 leader 已在 main 程序初始化完毕
leader_agent = ...                    # <- from your orchestration script
svc = GameService(leader_agent)
# ===================================================================
#                             UTILS & TYPES
# ===================================================================
app = FastAPI(
    title="LLM-PSRO Game Agent API",
    version="0.1.0",
    description="Expose best-response & simulation utilities to other agents",
)

# ------- request / response models --------
class BestRespIn(BaseModel):
    scene_id: str
    opponent_id: str
    opponent_sigma: dict[str, float] | None = None
    search_budget: int | None = 4

class BestRespOut(BaseModel):
    action: dict               # JSON-style action
    expected_reward: float

# ===================================================================
#                             METHOD
# ===================================================================
@app.post("/best_response", response_model=BestRespOut, tags=["PSRO"])
async def best_response(req: BestRespIn):
    try:
        result = await svc.query_best_response(
            scene_id=req.scene_id,
            opponent_id=req.opponent_id,
            opponent_sigma=req.opponent_sigma,
            search_budget=req.search_budget or 4,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health", tags=["infra"])
async def health_check():
    return {"status": "ok"}

# ===================================================================
#                             CLASS: ClassName
# ===================================================================

# ------------------------------------------------------------------ #
#                       Constructor
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Public API Methods
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Internal Methods
# ------------------------------------------------------------------ #

# ---------- ... ----------

# ~~~~~~ ... ~~~~~~

# >>>>>> ... <<<<<<

# ------------------------------------------------------------------ #
#                       Utility Methods / Static Helpers
# ------------------------------------------------------------------ #

# ===================================================================
#                             MAIN
# ===================================================================
