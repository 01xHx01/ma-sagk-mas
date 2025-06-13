import os
from dotenv import load_dotenv
from pathlib import Path
from typing import Any, Dict

# Project path settings
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "KnowledgeBase"
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)

# Memory types
TYPE_SCENARIO = "scenario"
TYPE_REFLECTION = "reflection"
TYPE_PROCEDURE = "procedure"
TYPE_SEMANTICS = "semantics"

# Default Configuration
DEFAULT_CFG: Dict[str, Any] = {
    # scoring parameters ------------------------------------------------------
    "lambda": [0.5, 0.3, 0.2],  # λ1 λ2 λ3  for forget_score
    "mu": [0.5, 0.3, 0.2],  # μ1 μ2 μ3  for retain_score
    "forget_threshold": 1.2,
    # SM / STM size -----------------------------------------------------------
    "max_sm": 30,  # used as k for ConversationBufferWindowMemory
    "max_stm": 50,  # kept for compatibility (deque size)
    # LangChain STM params ----------------------------------------------------
    "stm_token_limit": 2000,
    "summary_model": "gpt-3.5-turbo",  # model for ConversationSummaryBufferMemory
    # LTM vector store --------------------------------------------------------
    "vector_model": "all-MiniLM-L6-v2",
    "embedding_db": str(KNOWLEDGE_BASE_DIR / "memory_vectors.db"),
    # Procedural memory -------------------------------------------------------
    "procedure_db": str(KNOWLEDGE_BASE_DIR / "procedure_memory.json"),
}

# Loading environment variables
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
