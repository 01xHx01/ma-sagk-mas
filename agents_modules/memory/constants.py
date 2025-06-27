# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import json
from dotenv import load_dotenv
from pathlib import Path
from typing import Any, Dict

# ========== Third-Party Packages ==========
from langchain.schema import AIMessage, HumanMessage, SystemMessage

# ========== Internal Application Modules ==========

# ==============================================================================
# Environment Variables
# ==============================================================================
load_dotenv()
OPEN_API_KEY = os.getenv("OPENAI_API_KEY")
REDIS_URL = os.getenv("REDIS_URL")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# ==============================================================================
# Project Paths
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "KnowledgeBase"
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
# ==============================================================================
# Memory Types
# ==============================================================================
TYPE_WORKING    = "working"
TYPE_SCENARIO = "scenario"
TYPE_SEMANTICS = "semantics"
TYPE_PROCEDURE = "procedure"
TYPE_REFLECTION = "reflection"

# ==============================================================================
# Memory system Default Configuration
# ==============================================================================
MEMORY_SYSTEM_DEFAULT_CFG: Dict[str, Any] = {
    # LLM configuration
    "LLM": {
        "MODEL_NAME": "gpt-4o",
        "TEMPERATURE": 0.0,
    },
    "CLASSIFIER_LLM": {
        "MODEL_NAME": "gpt-4o",
        "TEMPERATURE": 0.0,
    },
    "CLASSIFIER_PROMPT": (
                "You are a memory classification module. "
                "Classify the following event into one of: semantic / scenario / procedure. "
                "Return only one of: semantic, scenario, procedure.\n\n{event_json}"
            )
}

# ==============================================================================
# Memory gate configuration
# ==============================================================================
MEMORY_GATE_DEFAULT_CFG = {
    "lambda": [0.5, 0.3, 0.2],
    "mu": [0.5, 0.3, 0.2],
    "forget_threshold": 1.2,
    "filter_params": {
        "quality_threshold": 0.6,
        "privacy_threshold": 0.6,
        "value_threshold": 0.7
    }
}
# ==============================================================================
# Working memory configuration
# ==============================================================================
WORKING_MEMORY_DEFAULT_CFG = {
    "wm_ttl": 600,
    "max_wm": 20,
    "working_db": str(KNOWLEDGE_BASE_DIR / "wm_index"),
    "wm_checkpoints": str(KNOWLEDGE_BASE_DIR / "wm_checkpoints"),
    "ROLE_MAP": {
        "human": HumanMessage,
        "user_input": HumanMessage,
        "system": SystemMessage,
        "self_state": SystemMessage,
        "env_change": SystemMessage,
        "ext_knowledge": SystemMessage,
        "feedback": SystemMessage,
        "ai": AIMessage,
        "agent": AIMessage,
        "agent_msg": AIMessage,
    }
}

# ==============================================================================
# Short-term memory configuration
# ==============================================================================
SHORT_TERM_MEMORY_DEFAULT_CFG = {
    "max_stm": 50,
    "stm_ttl": 600,
    "stm_db": str(KNOWLEDGE_BASE_DIR / "stm_index"),
    "vector_model": "all-MiniLM-L6-v2",
}

# ==============================================================================
# Long-term learning memory configuration
# ==============================================================================
LEARNING_MEMORY_DEFAULT_CFG = {
    # Vector index configuration
    "INDEX_NAME": {
        "REFLECTION": "reflection-index",
        "TASK": "task-index",
        "SCENARIO": "scenario-index",
    },

    "VECTOR_INDEX": {
        "EMBEDDING_PROPERTY": "embedding",
        "SIMILARITY_FN": "cosine",
        #"SIMILARITY_FN": "euclidean",
        #"SIMILARITY_FN": "dot_product",
    },

    # Embedding model configuration
    "EMBEDDING": {
        "MODEL_NAME": "text-embedding-3-large",
    },

    # Node type
    "NODE_TYPE": {
        "REFLECTION": "Reflection",
        "TASK": "Task",
        "SCENARIO": "Scenario",
        "SCENARIO_FALLBACK": "general",
    },

    # LLM configuration
    "RAG_LLM": {
        "MODEL_NAME": "gpt-4o",
        "TEMPERATURE": 0.0,
    },
    "LLM": {
        "MODEL_NAME": "gpt-4o",
        "TEMPERATURE": 0.0,
    },
}
# ==============================================================================
# Semantic memory configuration
# ==============================================================================
SEMANTICS_MEMORY_DEFAULT_CFG = {
    "semantic_db": str(KNOWLEDGE_BASE_DIR / "semantic_db"/"index.faiss"),
    "SIMILARITY_THRESHOLD": 0.95,
    "DEFAULT_QUERY_TOP_K": 3,
    "vector_model": "all-MiniLM-L6-v2",
    "DEFAULT_META" : {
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
    },
}
# ==============================================================================
# Scenario memory configuration
# ==============================================================================
SCENARIO_MEMORY_DEFAULT_CFG = {
    "DEFAULT_SEMANTIC_TYPE": "task",

    # Query configuration
    "QUERY_DEFAULT_TOP_K": 5,
    "QUERY_PATH_HOPS": 2,

    # LLM configuration
    "LLM": {
        "MODEL_NAME": "gpt-4o",
        "TEMPERATURE": 0.0,
    },
    "CHUNK_CHAR_LEN": 800,
    "TRIPLET_PROMPT": (
    "You are an industrial‑automation assistant. "
    "Extract *all* factual triples as a JSON list of objects with keys 'head', 'relation', 'tail' "
    "from the following text. If none, return an empty JSON list. Do *not* add any other keys.\n\n"  # noqa: E501
),

    # Embedding model configuration
    "VECTOR_INDEX": {
        "SIMILARITY_FN": "cosine",
        # "SIMILARITY_FN": "euclidean",
        # "SIMILARITY_FN": "dot_product",
    },
    "EMBEDDING": {
        "MODEL_NAME": "text-embedding-3-large",
    },
}
# ==============================================================================
# Procedural memory configuration
# ==============================================================================
PROCEDURE_MEMORY_DEFAULT_CFG = {
    "procedure_db": str(KNOWLEDGE_BASE_DIR / "procedure_db" / "procedure_memory.json"),
    "QUERY_DEFAULT_TOP_K": 5,
}