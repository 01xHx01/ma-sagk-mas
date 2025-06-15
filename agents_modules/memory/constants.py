import os
from dotenv import load_dotenv
from pathlib import Path
from typing import Any, Dict

# Project path settings
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "KnowledgeBase"
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)

# Memory types
TYPE_WORKING    = "working"
TYPE_SCENARIO = "scenario"
TYPE_SEMANTICS = "semantics"
TYPE_PROCEDURE = "procedure"
TYPE_REFLECTION = "reflection"

# Default Configuration
DEFAULT_CFG: Dict[str, Any] = {
    # scoring parameters ------------------------------------------------------
    "lambda": [0.5, 0.3, 0.2],  # λ1 λ2 λ3  for forget_score
    "mu": [0.5, 0.3, 0.2],  # μ1 μ2 μ3  for retain_score
    "forget_threshold": 1.2,

    # SM / STM /WM size -----------------------------------------------------------
    "max_sm": 30,  # used as k for ConversationBufferWindowMemory
    "max_stm": 50,  # kept for compatibility (deque size)
    "max_wm": 20, # Working Memory Window Size
    "wm_k": 3,

    # LTM vector store --------------------------------------------------------
    "vector_model": "all-MiniLM-L6-v2",
    "embedding_db": str(KNOWLEDGE_BASE_DIR),
    # Procedural memory -------------------------------------------------------
    "procedure_db": str(KNOWLEDGE_BASE_DIR / "procedure_memory.json"),
    "working_db": str(KNOWLEDGE_BASE_DIR / "wm_index"),
    "wm_checkpoints": str(KNOWLEDGE_BASE_DIR / "wm_checkpoints"),
}

# Loading environment variables
load_dotenv()
REDIS_URL = os.getenv("REDIS_URL")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# Semantic memory meta
DEFAULT_META = {
    "source": "agent",
    "timestamp": None,
    "task_id": None,
    "scenario": "general",
    "operator": "unknown",
    "operator_role": "unknown",
    "location": "unknown",
    "shift": "unspecified",
    "device_id": None,
    "device_status": "unknown",
    "priority": "normal",
    "env_conditions": "unknown",
    "duration_sec": None,
    "fault_code": None,
    "resolution": None,
    "tags": [],
    "note_type": "reflection"
}