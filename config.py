# ===================================================================
#                             IMPORTS
# ===================================================================
import os
from dotenv import load_dotenv
from typing import Dict, Any
from pathlib import Path

# ========== Third-Party Packages ==========
from langchain.prompts import PromptTemplate
from langchain.schema import AIMessage, HumanMessage, SystemMessage

# ===================================================================
#                             Environment Settings
# ===================================================================
load_dotenv()
ENV = {
    "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
    "LANGFUSE_PUBLIC_KEY": os.getenv("LANGFUSE_PUBLIC_KEY", ""),
    "LANGFUSE_SECRET_KEY": os.getenv("LANGFUSE_SECRET_KEY", ""),
    "LANGFUSE_HOST": os.getenv("LANGFUSE_HOST", ""),
    "NEO4J_URI": os.getenv("NEO4J_URI", ""),
    "NEO4J_USERNAME": os.getenv("NEO4J_USERNAME", ""),
    "NEO4J_PASSWORD": os.getenv("NEO4J_PASSWORD", ""),
    "REDIS_URL": os.getenv("REDIS_URL", ""),
}

# ===================================================================
#                             Path Settings
# ===================================================================
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = Path(__file__).resolve().parent /"logs"

# ===================================================================
#                             Perception Config
# ===================================================================
USER_INPUT_PROMPT = PromptTemplate.from_template("""
You are an intelligent assistant.

Task: Analyze the following user input. Summarize it semantically, extract intent and target entity, assign priority (High, Medium, Low), and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: summary, intent, target, priority, source (set to "user"), confidence_score.
""")

SELF_STATE_PROMPT = PromptTemplate.from_template("""
You are an internal monitoring module.

Task: Summarize the agent's current internal state, extract task status and role, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: summary, task_status, role, priority, source (set to "internal"), confidence_score.
""")

TOOL_RESULT_PROMPT = PromptTemplate.from_template("""
You are a system analyzing tool execution results.

Task: Summarize the execution, extract tool name, arguments used, result status, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: summary, tool, args, result, priority, source (set to "tool"), confidence_score.
""")

SENSOR_EVENT_PROMPT = PromptTemplate.from_template("""
You are a sensor event summarizer.

Task: Summarize the sensor event, extract sensor ID, value, timestamp, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: summary, sensor_id, value, timestamp, priority, confidence_score.
""")

ENV_CHANGE_PROMPT = PromptTemplate.from_template("""
You are an environment change analyzer.

Task: Summarize the change, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: summary, source (set to "environment"), priority, confidence_score.
""")

AGENT_MSG_PROMPT = PromptTemplate.from_template("""
You are an inter-agent communication interpreter.

Task: Summarize the message, extract sender ID, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: message, sender_id, priority, confidence_score.
""")

EXT_KNOWLEDGE_PROMPT = PromptTemplate.from_template("""
You are an external knowledge processor.

Task: Summarize the provided knowledge, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: summary, source (set to "external"), priority, confidence_score.
""")

FEEDBACK_PROMPT = PromptTemplate.from_template("""
You are a feedback analyzer.

Task: Summarize the feedback, assign priority, and provide a confidence score following the {schema}.

Input:
{raw_input}

Return a JSON object with fields: comment, source (set to "user"), priority, confidence_score.
""")

PERCEPTION__DEFAULT_CFG = {
    "model_name": "gpt-4o",
    "temperature": 0.2,
    "schema_config_path": "agents_modules/perception/perception_schema_config.json",
    "categories": [
        "user_input",
        "self_state",
        "tool_result",
        "sensor_event",
        "env_change",
        "agent_msg",
        "ext_knowledge",
        "feedback"
    ],
    "router_prompt": (
                "Please determine which type of perception input the following input belongs to:\n"
                "(self_state, env_change, agent_msg, user_input, ext_knowledge, feedback):\n"
            ),
    "processor_prompts": {
        "user_input": USER_INPUT_PROMPT,
        "self_state": SELF_STATE_PROMPT,
        "tool_result": TOOL_RESULT_PROMPT,
        "sensor_event": SENSOR_EVENT_PROMPT,
        "env_change": ENV_CHANGE_PROMPT,
        "agent_msg": AGENT_MSG_PROMPT,
        "ext_knowledge": EXT_KNOWLEDGE_PROMPT,
        "feedback": FEEDBACK_PROMPT
    }
}

# ===================================================================
#                             World Model
# ===================================================================
WORLD_MODEL_ROOT = Path(__file__).resolve().parent / "agents_modules" / "world_model"
CHECK_POINT_DIR = WORLD_MODEL_ROOT / "checkpoints"
CHECK_POINT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_TRANSITION_GRAPH_PATH = WORLD_MODEL_ROOT / "transition_model"
COGNITION_ADAPTER_PROMPT = (
            "You are a model correction interpreter. Based on the following reflection content, "
            "generate a cognition_reflection JSON object containing adjust_transition "
            "(adjust_type, value) and meta (source_state, target_state).\n\n"
            "Reflection content:\n{reflection}\n\n"
            "{format_instructions}\n"
            "Return JSON object only, no extra explanation."
        )
WORLD_MODEL_DEFAULT_CFG = {
    "PERCEPTION_CATEGORIES": PERCEPTION__DEFAULT_CFG["categories"],
    "MAX_HISTORY": 50,
    "CHECKPOINT_DIR": CHECK_POINT_DIR,
    "TRANSITION_MODEL_DEFAULT_CFG": {
        "TRANSITION_GRAPH": str(DEFAULT_TRANSITION_GRAPH_PATH / "transition_graph.json"),
        "GRAPH_VISUALIZATION": str(DEFAULT_TRANSITION_GRAPH_PATH / "transition_graph.png")
    },
    "SAVE_THRESHOLD_TRANSITION": 0.8

}

ENVIRONMENT_LAYOUT = {
    "layout_type": "industrial_line_detailed",
    "zones": [
        {
            "zone_id": "Z1",
            "description": "Bottle feed area",
            "devices": ["Belt", "Bottle sensor", "Switch with drive"],
            "entry_points": ["ENTRY"],
            "exit_points": ["Z2"],
            "position": [0, 0],
            "size_mm": [500, 1000]
        },
        {
            "zone_id": "Z2",
            "description": "Barcode scanning & buffer area",
            "devices": ["Barcode scanner", "Light barrier", "Switch with drive"],
            "entry_points": ["Z1"],
            "exit_points": ["Z3", "Z4"],
            "position": [500, 0],
            "size_mm": [800, 1000]
        },
        {
            "zone_id": "Z3",
            "description": "Left sorting and accumulation",
            "devices": ["Light barrier", "Belt", "Switch with drive"],
            "entry_points": ["Z2"],
            "exit_points": ["Z5"],
            "position": [1300, -500],
            "size_mm": [700, 1000]
        },
        {
            "zone_id": "Z4",
            "description": "Right sorting and accumulation",
            "devices": ["Light barrier", "Belt", "Switch with drive"],
            "entry_points": ["Z2"],
            "exit_points": ["Z6"],
            "position": [1300, 500],
            "size_mm": [700, 1000]
        },
        {
            "zone_id": "Z5",
            "description": "Left final buffer",
            "devices": ["Light barrier", "Belt"],
            "entry_points": ["Z3"],
            "exit_points": ["OUTLET_LEFT"],
            "position": [2000, -500],
            "size_mm": [800, 800]
        },
        {
            "zone_id": "Z6",
            "description": "Right final buffer",
            "devices": ["Light barrier", "Belt"],
            "entry_points": ["Z4"],
            "exit_points": ["OUTLET_RIGHT"],
            "position": [2000, 500],
            "size_mm": [800, 800]
        }
    ],
    "conveyor_paths": [
        {"from": "ENTRY", "to": "Z1", "distance_mm": 500},
        {"from": "Z1", "to": "Z2", "distance_mm": 800},
        {"from": "Z2", "to": "Z3", "distance_mm": 1000},
        {"from": "Z2", "to": "Z4", "distance_mm": 1000},
        {"from": "Z3", "to": "Z5", "distance_mm": 700},
        {"from": "Z4", "to": "Z6", "distance_mm": 700},
        {"from": "Z5", "to": "OUTLET_LEFT", "distance_mm": 500},
        {"from": "Z6", "to": "OUTLET_RIGHT", "distance_mm": 500}
    ],
    "sensors": [
        {"id": "S1", "type": "Bottle sensor", "location": "Z1"},
        {"id": "S2", "type": "Barcode scanner", "location": "Z2"},
        {"id": "S3", "type": "Light barrier", "location": "Z3"},
        {"id": "S4", "type": "Light barrier", "location": "Z4"},
        {"id": "S5", "type": "Light barrier", "location": "Z5"},
        {"id": "S6", "type": "Light barrier", "location": "Z6"}
    ],
    "actuators": [
        {"id": "A1", "type": "Switch with drive", "location": "Z1"},
        {"id": "A2", "type": "Switch with drive", "location": "Z2"},
        {"id": "A3", "type": "Switch with drive", "location": "Z3"},
        {"id": "A4", "type": "Switch with drive", "location": "Z4"}
    ],
    "robot_position": [0, 0],
    "target_positions": [["OUTLET_LEFT"], ["OUTLET_RIGHT"]],
    "obstacles": []
}

# ===================================================================
#                             Memory Config
# ===================================================================

# ========== Project Paths ==========
PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "KnowledgeBase"
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)

# ========== Memory Types ==========
TYPE_WORKING    = "working"
TYPE_SCENARIO = "scenario"
TYPE_SEMANTICS = "semantics"
TYPE_PROCEDURE = "procedure"
TYPE_REFLECTION = "reflection"

# ========== Memory system Default Configuration ==========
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

# ========== Memory gate configuration ==========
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

# ========== Working memory configuration ==========
WORKING_MEMORY_DEFAULT_CFG = {
    "wm_ttl": 600,
    "max_wm": 20,
    "working_db": str(KNOWLEDGE_BASE_DIR / "wm_index"),
    "wm_checkpoints": str(KNOWLEDGE_BASE_DIR / "wm_checkpoints"),
    "ROLE_MAP": {
        "user": HumanMessage,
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

# ========== Short-term memory configuration ==========
SHORT_TERM_MEMORY_DEFAULT_CFG = {
    "max_stm": 50,
    "stm_ttl": 600,
    "stm_db": str(KNOWLEDGE_BASE_DIR / "stm_index"),
    "vector_model": "all-MiniLM-L6-v2",
}

# ========== Long-term learning memory configuration ==========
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

# ========== Semantic memory configuration ==========
SEMANTICS_MEMORY_DEFAULT_CFG = {
    "semantic_db": str(KNOWLEDGE_BASE_DIR / "semantic_db"/"index.faiss"),
    "SIMILARITY_THRESHOLD": 0.95,
    "DEFAULT_QUERY_TOP_K": 3,
    "vector_model": "all-MiniLM-L6-v2",
    "DEFAULT_META": {
        "source": "agent",
        "ts": None,
        "task_id": None,
        "scenario": "general",
        "operator": "unknown",
        "operator_role": "unknown",
        "location": "unknown",
        "shift": "unspecified",
        "device_id": None,
        "status": "unknown",
        "priority": "normal",
        "env_conditions": "unknown",
        "duration_sec": None,
        "fault_code": None,
        "result": None,
        "tags": [],
        "note_type": "reflection"
    }
}

# ========== Scenario memory configuration ==========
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

# ========== Procedural memory configuration ==========
PROCEDURE_MEMORY_DEFAULT_CFG = {
    "procedure_db": str(KNOWLEDGE_BASE_DIR / "procedure_db" / "procedure_memory.json"),
    "QUERY_DEFAULT_TOP_K": 5,
}
# ===================================================================
#                             Cognition module
# ===================================================================

# ========== Reasoning configuration ==========
DEFAULT_COT_PROMPT = PromptTemplate.from_template(
    """You are an expert assistant. Think through the problem step‑by‑step.
    Context snippets (may be empty):
    {context}

    Question: {question}
    Let's think step by step."""
)

PROMPTS_PATHS = [
            BASE_DIR/ "agents_modules"/"cognition" / "prompts" / "prompts1.txt",
            BASE_DIR/ "agents_modules"/"cognition"  / "prompts" / "prompts2.txt",
            BASE_DIR/ "agents_modules"/"cognition"  / "prompts" / "prompts3.txt",
        ]

# ========== Learning configuration ==========
LEARNING_DEFAULT_CFG = {
    "reflect_every": 1,
    "summarise_every": 50,
    "vector_model": "all-MiniLM-L6-v2",
}

FAILURE_ANALYSE_PROMPT = (
    "You are a failure analysis agent. Given the following context, analyze why the failure occurred and suggest improvements.\n\n"
    "Step 1: Generate a short list of alternative thought paths that might avoid the failure. Return this as 'failure_chain'.\n\n"
    "Step 2: Choose the next reasoning strategy. Here is a brief summary of each strategy's strengths:\n\n"
    "- 'cot': Good for step-by-step analytical thinking but may be slow.\n"
    "- 'tot': Explores multiple reasoning paths; useful for complex, open-ended tasks.\n"
    "- 'dspy_cot': Similar to 'cot' but optimized via DSPy modules.\n"
    "- 'dspy_react': Combines reasoning and tool usage; best for interactive or action-based tasks.\n"
    "- 'dspy_verify': Focuses on verification and consistency; good for high-stakes correctness.\n"
    "- 'dspy_bon': Selects the best of multiple chains; useful when multiple options exist.\n"
    "- 'dspy_mcc': Runs and compares multiple chains in parallel; best for thorough exploration.\n"
    "- 'cotLC': Chain-of-thought with LangChain; practical for standard reasoning tasks.\n"
    "- 'totLC': Tree-of-thought with LangChain; better for multi-path exploration.\n"
    "- 'reactLC': ReAct using LangChain; good for integrating tools in reasoning.\n"
    "- 'verifyLC': Verifies multiple generations; strong for correctness-focused tasks.\n"
    "- 'self_consistencyLC': Self-consistent voting among outputs; increases reliability.\n"
    "- 'multi_promptLC': Uses multiple prompts to compare; helpful when prompt diversity is needed.\n\n"
    "⚠️ IMPORTANT: The 'suggested_strategy' field MUST be EXACTLY one of the keys above, and NOTHING ELSE. "
    "Write ONLY the exact string of the key, no sentences or explanations.\n\n"
    "Step 3: Provide concise meta-level advice on how to improve future reasoning or planning. Return this as 'meta_advice'.\n\n"
    "⚠️ IMPORTANT: Repeat — 'suggested_strategy' must be ONLY the key string exactly as above. No full sentences or extra text.\n\n"
    "Return your analysis strictly as a JSON object with these fields: 'failure_chain', 'suggested_strategy', and 'meta_advice'.\n\n"
    "Goal: {goal}\n"
    "Task Type: {task_type}\n"
    "Strategy: {strategy}\n" 
    "Thought: {thought}\n"
    "Action: {action}\n"
    "Failure: {failure}\n\n"
    "{format_instructions}"
)

REFLECTION_GENERATION_PROMPT = (
        "You are a reflection generator that produces THREE reflections (low / mid / high) "
        "to help the agent improve after a failed action.\n\n"
        "Action: {action}\nFailure: {failure}\nGoal: {goal}\nStrategy: {strategy}\n\n"
        "{format_instructions}"
    )

LONG_TERM_LEARNING_PROMPT = (
            "You are a long-term summary agent. Given the following episodes, summarize the key points, "
            "list newly learned strategies, highlight potential failure causes, and provide meta-level advice for future tasks.\n\n"
            "Episodes:\n{episodes}\n\n"
            "{format_instructions}"
        )
# ===================================================================
#                             ...
# ===================================================================