# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import time
from typing import Any, Dict, Optional, Tuple

# ========== Third-Party Packages ==========
from pydantic import BaseModel, Field

# ========== Internal Application Modules ==========

# ===================================================================
#                             CLASS: EventRecord
# ===================================================================
class EventRecord(BaseModel):
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    task_id: str  # The task ID to which the event belongs
    agent_id: str  # The agent/role ID that triggered this event
    type: str  # Event type (such as THINKING / TOOL_CALL, etc.)
    content: str  # Event body content
    context: Optional[str] = None  # Optional, context summary
    tool: Optional[str] = None  # Optional, tool name used
    args: Optional[Dict[str, Any]] = None  # Optional, tool call parameters
    result: Optional[str] = None  # Optional, tool call result
    ts: float = Field(default_factory=lambda: time.time())  # Timestamp (default current time)
    meta: Optional[Dict[str, Any]] = Field(default_factory=dict)  # Optional, additional meta-information

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def to_text_blob(self) -> str:
        """Convert to JSON string blob for STM storage"""
        return json.dumps(
            self.model_dump(),
            ensure_ascii=False,
            indent=2
        )

    def to_summary_line(self) -> str:
        """Formatted as a simple summary line (for Reflection / debug)"""
        timestamp_str = time.strftime('%Y-%m-%d %H:%M:%S',
                                      time.localtime(self.ts))
        return f"[{self.type}] ({self.agent_id} @ {timestamp_str}): {self.content}"
