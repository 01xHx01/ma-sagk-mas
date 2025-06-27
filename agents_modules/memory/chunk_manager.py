"""
@File: chunk_manager$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time
import json
from dataclasses import dataclass
from typing import List, Dict

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
@dataclass
class ProceduralChunk:
    name: str
    steps: List[Dict[str, any]]
    frequency: int = 1
    last_used: float = 0.0
    score: float = 1.0

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class ChunkManager:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self):
        self.chunks: Dict[str, ProceduralChunk] = {}

    def observe(
            self,
            tool_trace: List[Dict[str, any]]
    ):
        """Enter a task tool call trace and try to form a chunk"""
        key = self._encode(tool_trace)
        if key not in self.chunks:
            self.chunks[key] = ProceduralChunk(
                name=f"chunk_{len(self.chunks)}",
                steps=tool_trace,
                frequency=1,
                last_used=time.time()
            )
        else:
            self.chunks[key].frequency += 1
            self.chunks[key].last_used = time.time()

    def get_top_chunks(
            self,
            top_k: int = 3
    ) -> List[ProceduralChunk]:
        return sorted(self.chunks.values(), key=lambda c: -c.frequency)[:top_k]

    @staticmethod
    def _encode(trace: List[Dict[str, any]]) -> str:
        return "|".join([step["tool_name"] + json.dumps(step["args"], sort_keys=True) for step in trace])

