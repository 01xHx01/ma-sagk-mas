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
    "QDRANT_HOST": os.getenv("QDRANT_HOST", "localhost"),
    "QDRANT_PORT": int(os.getenv("QDRANT_PORT", "6333")),
}

# ===================================================================
#                             Path Settings
# ===================================================================
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = Path(__file__).resolve().parent /"logs"

# ===================================================================
#                             Utils Config
# ===================================================================

# ========== ScenarioRegistry ==========
SCENARIO_REGISTRY_DEFAULT_CFG = {
    "scenario_file": str(BASE_DIR/"src" / "meta_strategy" / "scenario.json" ),
    "default_data": {"default": {"desc": "fallback when context unclear"}},
    "default_llm_threshold": 0.85,
    "default_distance_threshold": 0.82
}
# ===================================================================
#                             Perception Config
# ===================================================================
AGENT_MSG_PROMPT = (
    "You are an expert information extractor. Your task is to analyze user input text "
    "and extract all possible fields for a MemoryItem, strictly returning only a JSON object "
    "with no explanations.\n\n"
    "Only include the following fields (if missing, you may omit or set to null):\n"
    "- msg_role\n"
    "- agent_id\n"
    "- task_id\n"
    "- type\n"
    "- content\n"
    "- source\n"
    "- tool\n"
    "- args: The args field must be a valid JSON object, not a string.\n"
    "- result\n"
    "- status\n"
    "- entity\n"
    "- context\n\n"
    "Example JSON:\n"
    "{\n"
    "  \"msg_role\": \"task\",\n"
    "  \"agent_id\": \"R2\",\n"
    "  \"task_id\": \"TSK_2025\",\n"
    "  \"type\": \"tool_call\",\n"
    "  \"content\": \"Robot arm moved to X=10, Y=20.\",\n"
    "  \"source\": \"sensor_42\",\n"
    "  \"tool\": \"arm.move_to\",\n"
    "  \"args\": {\"x\": 10, \"y\": 20},\n"
    "  \"result\": \"success\",\n"
    "  \"status\": \"completed\",\n"
    "  \"entity\": \"part_5678\",\n"
    "  \"context\": \"alignment_phase\"\n"
    "}\n\n"
)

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
    ]
}

# ===================================================================
#                             World Model
# ===================================================================
WORLD_MODEL_ROOT = Path(__file__).resolve().parent/"src" / "agents_modules" / "world_model"
CHECK_POINT_DIR = WORLD_MODEL_ROOT / "checkpoints"
CHECK_POINT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_TRANSITION_GRAPH_PATH = WORLD_MODEL_ROOT / "transition_model"
COGNITION_ADAPTER_PROMPT = (
    # ---------- instruction ----------
    "You are a **Model-Correction Interpreter**. Read the reflection below and "
    "return **ONLY** one JSON object that follows the `CognitionReflection` schema.\n\n"
    "━━━━━━━━━━ Reflection ━━━━━━━━━━\n"
    "{reflection}\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

    # ---------- schema ----------
    "Schema requirements (keys & value types):\n"
    # braces escaped by doubling
    "{{\n"
    "  \"adjust_transition\": {{\n"
    "    \"adjust_type\": \"probability\" | \"reward\",\n"
    "    \"value\": number                       \n"
    "  }},\n"
    "  \"meta\": {{\n"
    "    \"source_state\": object,\n"
    "    \"target_state\": object\n"
    "  }}\n"
    "}}\n\n"

    # ---------- rules ----------
    "Rules:\n"
    "1. Output **only** the JSON object— no markdown, code fences or extra text.\n"
    "2. Do not add extra keys.\n"
    "3. Leave unknown fields as null or empty object {{}}.\n"
    "4. Do not modify numeric values already present in the reflection.\n\n"

    "{format_instructions}\n\n"

    # ---------- simple example ----------
    "Example (for illustration; do not repeat):\n"
    "Input ➜ {{\"adjust_transition\": {{\"adjust_type\":\"probability\",\"value\":0.3}}, "
    "\"meta\": {{\"source_state\":{{}},\"target_state\":{{}}}}}}\n"
    "Output ➜ {{\"adjust_transition\": {{\"adjust_type\":\"probability\",\"value\":0.3,"
    "\"reason\":\"low success rate\"}}, \"meta\": {{\"source_state\":{{}},\"target_state\":{{}}}}}}\n"
)

WORLD_MODEL_DEFAULT_CFG = {
    "PERCEPTION_CATEGORIES": PERCEPTION__DEFAULT_CFG["categories"],
    "MAX_HISTORY": 50,
    "CHECKPOINT_DIR": CHECK_POINT_DIR,
    "TRANSITION_MODEL_DEFAULT_CFG": {
        "TRANSITION_GRAPH": DEFAULT_TRANSITION_GRAPH_PATH,
        "GRAPH_VISUALIZATION": str(DEFAULT_TRANSITION_GRAPH_PATH / "transition_graph.png")
    },
    "SAVE_THRESHOLD_TRANSITION": 0.8

}

BACKGROUND = """
You are operating within the myJoghurt industrial demonstrator developed 
by TUM and partners to model a highly modular, cyber-physical production system. 

The system layout includes:

CONVEYOR = 
Belt_ENTRY_S1              ↦ type                 ↦ ConveyorBelt;
Belt_ENTRY_S1              ↦ located_between      ↦ "ENTRY|S1";
Belt_ENTRY_S1              ↦ length_mm            ↦ "160";
Belt_ENTRY_S1              ↦ default_speed_mps    ↦ "0.50";
Belt_ENTRY_S1              ↦ supports_action      ↦ control_conveyor;
Belt_ENTRY_S1              ↦ downstream_switch    ↦ Switch_1;

Belt_S10_S1                ↦ type                 ↦ ConveyorBelt;
Belt_S10_S1                ↦ located_between      ↦ "S10|S1";
Belt_S10_S1                ↦ length_mm            ↦ "260";
Belt_S10_S1                ↦ default_speed_mps    ↦ "0.60";
Belt_S10_S1                ↦ supports_action      ↦ control_conveyor;
Belt_S10_S1                ↦ upstream_switch      ↦ Switch_10;
Belt_S10_S1                ↦ downstream_switch    ↦ Switch_1;

Belt_S1_S10                ↦ type                 ↦ ConveyorBelt;
Belt_S1_S10                ↦ located_between      ↦ "S1|S10";
Belt_S1_S10                ↦ length_mm            ↦ "260";
Belt_S1_S10                ↦ default_speed_mps    ↦ "0.60";
Belt_S1_S10                ↦ supports_action      ↦ control_conveyor;
Belt_S1_S10                ↦ upstream_switch      ↦ Switch_1;
Belt_S1_S10                ↦ downstream_switch    ↦ Switch_10;

Belt_S1_S2                 ↦ type                 ↦ ConveyorBelt;
Belt_S1_S2                 ↦ located_between      ↦ "S1|S2";
Belt_S1_S2                 ↦ length_mm            ↦ "250";
Belt_S1_S2                 ↦ default_speed_mps    ↦ "0.60";
Belt_S1_S2                 ↦ supports_action      ↦ control_conveyor;
Belt_S1_S2                 ↦ upstream_switch      ↦ Switch_1;
Belt_S1_S2                 ↦ downstream_switch    ↦ Switch_2;

Belt_S2_S1                 ↦ type                 ↦ ConveyorBelt;
Belt_S2_S1                 ↦ located_between      ↦ "S2|S1";
Belt_S2_S1                 ↦ length_mm            ↦ "250";
Belt_S2_S1                 ↦ default_speed_mps    ↦ "0.60";
Belt_S2_S1                 ↦ supports_action      ↦ control_conveyor;
Belt_S2_S1                 ↦ upstream_switch      ↦ Switch_2;
Belt_S2_S1                 ↦ downstream_switch    ↦ Switch_1;

Belt_S2_S3                 ↦ type                 ↦ ConveyorBelt;
Belt_S2_S3                 ↦ located_between      ↦ "S2|S3";
Belt_S2_S3                 ↦ length_mm            ↦ "300";
Belt_S2_S3                 ↦ default_speed_mps    ↦ "0.60";
Belt_S2_S3                 ↦ supports_action      ↦ control_conveyor;
Belt_S2_S3                 ↦ upstream_switch      ↦ Switch_2;
Belt_S2_S3                 ↦ downstream_switch    ↦ Switch_3;

Belt_S3_S2                 ↦ type                 ↦ ConveyorBelt;
Belt_S3_S2                 ↦ located_between      ↦ "S3|S2";
Belt_S3_S2                 ↦ length_mm            ↦ "300";
Belt_S3_S2                 ↦ default_speed_mps    ↦ "0.60";
Belt_S3_S2                 ↦ supports_action      ↦ control_conveyor;
Belt_S3_S2                 ↦ upstream_switch      ↦ Switch_3;
Belt_S3_S2                 ↦ downstream_switch    ↦ Switch_2;

Belt_OUT_S3                ↦ type                 ↦ ConveyorBelt;
Belt_OUT_S3                ↦ located_between      ↦ "S3|OUT_S3";
Belt_OUT_S3                ↦ length_mm            ↦ "200";
Belt_OUT_S3                ↦ default_speed_mps    ↦ "0.45";
Belt_OUT_S3                ↦ supports_action      ↦ control_conveyor;
Belt_OUT_S3                ↦ upstream_switch      ↦ Switch_3;

Belt_S3_S4                 ↦ type                 ↦ ConveyorBelt;
Belt_S3_S4                 ↦ located_between      ↦ "S3|S4";
Belt_S3_S4                 ↦ length_mm            ↦ "450";
Belt_S3_S4                 ↦ default_speed_mps    ↦ "0.60";
Belt_S3_S4                 ↦ supports_action      ↦ control_conveyor;
Belt_S3_S4                 ↦ upstream_switch      ↦ Switch_3;
Belt_S3_S4                 ↦ downstream_switch    ↦ Switch_4;

Belt_S4_S3                 ↦ type                 ↦ ConveyorBelt;
Belt_S4_S3                 ↦ located_between      ↦ "S4|S3";
Belt_S4_S3                 ↦ length_mm            ↦ "450";
Belt_S4_S3                 ↦ default_speed_mps    ↦ "0.60";
Belt_S4_S3                 ↦ supports_action      ↦ control_conveyor;
Belt_S4_S3                 ↦ upstream_switch      ↦ Switch_4;
Belt_S4_S3                 ↦ downstream_switch    ↦ Switch_3;

# ==== Middle ring (left→right) ====
Belt_S8_S10                ↦ type                 ↦ ConveyorBelt;
Belt_S8_S10                ↦ located_between      ↦ "S8|S10";
Belt_S8_S10                ↦ length_mm            ↦ "400";
Belt_S8_S10                ↦ default_speed_mps    ↦ "0.55";
Belt_S8_S10                ↦ supports_action      ↦ control_conveyor;
Belt_S8_S10                ↦ upstream_switch      ↦ Switch_8;
Belt_S8_S10                ↦ downstream_switch    ↦ Switch_10;

Belt_S10_S8                ↦ type                 ↦ ConveyorBelt;
Belt_S10_S8                ↦ located_between      ↦ "S10|S8";
Belt_S10_S8                ↦ length_mm            ↦ "400";
Belt_S10_S8                ↦ default_speed_mps    ↦ "0.55";
Belt_S10_S8                ↦ supports_action      ↦ control_conveyor;
Belt_S10_S8                ↦ upstream_switch      ↦ Switch_10;
Belt_S10_S8                ↦ downstream_switch    ↦ Switch_8;

Belt_S8_S7                 ↦ type                 ↦ ConveyorBelt;
Belt_S8_S7                 ↦ located_between      ↦ "S8|S7";
Belt_S8_S7                 ↦ length_mm            ↦ "250";
Belt_S8_S7                 ↦ default_speed_mps    ↦ "0.60";
Belt_S8_S7                 ↦ supports_action      ↦ control_conveyor;
Belt_S8_S7                 ↦ upstream_switch      ↦ Switch_8;
Belt_S8_S7                 ↦ downstream_switch    ↦ Switch_7;

Belt_S7_S8                 ↦ type                 ↦ ConveyorBelt;
Belt_S7_S8                 ↦ located_between      ↦ "S7|S8";
Belt_S7_S8                 ↦ length_mm            ↦ "250";
Belt_S7_S8                 ↦ default_speed_mps    ↦ "0.60";
Belt_S7_S8                 ↦ supports_action      ↦ control_conveyor;
Belt_S7_S8                 ↦ upstream_switch      ↦ Switch_7;
Belt_S7_S8                 ↦ downstream_switch    ↦ Switch_8;

Belt_S7_S6                 ↦ type                 ↦ ConveyorBelt;
Belt_S7_S6                 ↦ located_between      ↦ "S7|S6";
Belt_S7_S6                 ↦ length_mm            ↦ "300";
Belt_S7_S6                 ↦ default_speed_mps    ↦ "0.60";
Belt_S7_S6                 ↦ supports_action      ↦ control_conveyor;
Belt_S7_S6                 ↦ upstream_switch      ↦ Switch_7;
Belt_S7_S6                 ↦ downstream_switch    ↦ Switch_6;

Belt_S6_S7                 ↦ type                 ↦ ConveyorBelt;
Belt_S6_S7                 ↦ located_between      ↦ "S6|S7";
Belt_S6_S7                 ↦ length_mm            ↦ "300";
Belt_S6_S7                 ↦ default_speed_mps    ↦ "0.60";
Belt_S6_S7                 ↦ supports_action      ↦ control_conveyor;
Belt_S6_S7                 ↦ upstream_switch      ↦ Switch_6;
Belt_S6_S7                 ↦ downstream_switch    ↦ Switch_7;

Belt_S6_S4                 ↦ type                 ↦ ConveyorBelt;
Belt_S6_S4                 ↦ located_between      ↦ "S6|S4";
Belt_S6_S4                 ↦ length_mm            ↦ "350";
Belt_S6_S4                 ↦ default_speed_mps    ↦ "0.60";
Belt_S6_S4                 ↦ supports_action      ↦ control_conveyor;
Belt_S6_S4                 ↦ upstream_switch      ↦ Switch_6;
Belt_S6_S4                 ↦ downstream_switch    ↦ Switch_4;

Belt_S4_S6                 ↦ type                 ↦ ConveyorBelt;
Belt_S4_S6                 ↦ located_between      ↦ "S4|S6";
Belt_S4_S6                 ↦ length_mm            ↦ "350";
Belt_S4_S6                 ↦ default_speed_mps    ↦ "0.60";
Belt_S4_S6                 ↦ supports_action      ↦ control_conveyor;
Belt_S4_S6                 ↦ upstream_switch      ↦ Switch_4;
Belt_S4_S6                 ↦ downstream_switch    ↦ Switch_6;

Belt_S6_S5                 ↦ type                 ↦ ConveyorBelt;
Belt_S6_S5                 ↦ located_between      ↦ "S6|S5";
Belt_S6_S5                 ↦ length_mm            ↦ "300";
Belt_S6_S5                 ↦ default_speed_mps    ↦ "0.60";
Belt_S6_S5                 ↦ supports_action      ↦ control_conveyor;
Belt_S6_S5                 ↦ upstream_switch      ↦ Switch_6;
Belt_S6_S5                 ↦ downstream_switch    ↦ Switch_5;

Belt_S5_S6                 ↦ type                 ↦ ConveyorBelt;
Belt_S5_S6                 ↦ located_between      ↦ "S5|S6";
Belt_S5_S6                 ↦ length_mm            ↦ "300";
Belt_S5_S6                 ↦ default_speed_mps    ↦ "0.60";
Belt_S5_S6                 ↦ supports_action      ↦ control_conveyor;
Belt_S5_S6                 ↦ upstream_switch      ↦ Switch_5;
Belt_S5_S6                 ↦ downstream_switch    ↦ Switch_6;

# ==== Upper connections (S8 ↔ S9 ↔ S5) ====
Belt_S8_S9                 ↦ type                 ↦ ConveyorBelt;
Belt_S8_S9                 ↦ located_between      ↦ "S8|S9";
Belt_S8_S9                 ↦ length_mm            ↦ "320";
Belt_S8_S9                 ↦ default_speed_mps    ↦ "0.55";
Belt_S8_S9                 ↦ supports_action      ↦ control_conveyor;
Belt_S8_S9                 ↦ upstream_switch      ↦ Switch_8;
Belt_S8_S9                 ↦ downstream_switch    ↦ Switch_9;

Belt_S9_S8                 ↦ type                 ↦ ConveyorBelt;
Belt_S9_S8                 ↦ located_between      ↦ "S9|S8";
Belt_S9_S8                 ↦ length_mm            ↦ "320";
Belt_S9_S8                 ↦ default_speed_mps    ↦ "0.55";
Belt_S9_S8                 ↦ supports_action      ↦ control_conveyor;
Belt_S9_S8                 ↦ upstream_switch      ↦ Switch_9;
Belt_S9_S8                 ↦ downstream_switch    ↦ Switch_8;

Belt_S9_S5                 ↦ type                 ↦ ConveyorBelt;
Belt_S9_S5                 ↦ located_between      ↦ "S9|S5";
Belt_S9_S5                 ↦ length_mm            ↦ "450";
Belt_S9_S5                 ↦ default_speed_mps    ↦ "0.55";
Belt_S9_S5                 ↦ supports_action      ↦ control_conveyor;
Belt_S9_S5                 ↦ upstream_switch      ↦ Switch_9;
Belt_S9_S5                 ↦ downstream_switch    ↦ Switch_5;

Belt_S5_S9                 ↦ type                 ↦ ConveyorBelt;
Belt_S5_S9                 ↦ located_between      ↦ "S5|S9";
Belt_S5_S9                 ↦ length_mm            ↦ "450";
Belt_S5_S9                 ↦ default_speed_mps    ↦ "0.55";
Belt_S5_S9                 ↦ supports_action      ↦ control_conveyor;
Belt_S5_S9                 ↦ upstream_switch      ↦ Switch_5;
Belt_S5_S9                 ↦ downstream_switch    ↦ Switch_9;

# ==== FS approaches ====
Belt_S10_FS1               ↦ type                 ↦ ConveyorBelt;
Belt_S10_FS1               ↦ description          ↦ "Approach to Filling Station 1";
Belt_S10_FS1               ↦ located_between      ↦ "S10|FS1_UP";
Belt_S10_FS1               ↦ length_mm            ↦ "150";
Belt_S10_FS1               ↦ default_speed_mps    ↦ "0.55";
Belt_S10_FS1               ↦ supports_action      ↦ control_conveyor;
Belt_S10_FS1               ↦ supports_action      ↦ conveyor_to_filling_transition;
Belt_S10_FS1               ↦ upstream_switch      ↦ Switch_10;

Belt_S4_FS2                ↦ type                 ↦ ConveyorBelt;
Belt_S4_FS2                ↦ description          ↦ "Approach to Filling Station 2";
Belt_S4_FS2                ↦ located_between      ↦ "S4|FS2_UP";
Belt_S4_FS2                ↦ length_mm            ↦ "150";
Belt_S4_FS2                ↦ default_speed_mps    ↦ "0.55";
Belt_S4_FS2                ↦ supports_action      ↦ control_conveyor;
Belt_S4_FS2                ↦ supports_action      ↦ conveyor_to_filling_transition;
Belt_S4_FS2                ↦ upstream_switch      ↦ Switch_4;

# ==== Buffer slots ====
Belt_EB_BUFFER_SLOT        ↦ type                 ↦ ConveyorBelt;
Belt_EB_BUFFER_SLOT        ↦ description          ↦ "Robot slot on EB buffer";
Belt_EB_BUFFER_SLOT        ↦ located_in           ↦ EB_BUFFER;
Belt_EB_BUFFER_SLOT        ↦ length_mm            ↦ "800";
Belt_EB_BUFFER_SLOT        ↦ default_speed_mps    ↦ "0.00";
Belt_EB_BUFFER_SLOT        ↦ supports_action      ↦ control_conveyor;

Belt_PB_BUFFER_SLOT        ↦ type                 ↦ ConveyorBelt;
Belt_PB_BUFFER_SLOT        ↦ description          ↦ "Robot slot on PB buffer";
Belt_PB_BUFFER_SLOT        ↦ located_in           ↦ PB_BUFFER;
Belt_PB_BUFFER_SLOT        ↦ length_mm            ↦ "800";
Belt_PB_BUFFER_SLOT        ↦ default_speed_mps    ↦ "0.00";
Belt_PB_BUFFER_SLOT        ↦ supports_action      ↦ control_conveyor;

SWITCH = 
Switch_1                    ↦ type                 ↦ SwitchWithDrive;
Switch_1                    ↦ located_in           ↦ S1;
Switch_1                    ↦ inlet_belt           ↦ Belt_ENTRY_S1|Belt_S10_S1|Belt_S2_S1;
Switch_1                    ↦ outlet_straight      ↦ Belt_S1_S2;     # 0°
Switch_1                    ↦ outlet_divert_A      ↦ Belt_S1_S10;    # 90°
Switch_1                    ↦ possible_angle_map   ↦ "0:to_S2|90:to_S10";
Switch_1                    ↦ default_angle_deg    ↦ "0";
Switch_1                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S2: Connects to S1 and S3
Switch_2                    ↦ type                 ↦ SwitchWithDrive;
Switch_2                    ↦ located_in           ↦ S2;
Switch_2                    ↦ inlet_belt           ↦ Belt_S1_S2|Belt_S3_S2;
Switch_2                    ↦ outlet_straight      ↦ Belt_S2_S3;     # 0°
Switch_2                    ↦ outlet_divert_A      ↦ Belt_S2_S1;     # 90°
Switch_2                    ↦ possible_angle_map   ↦ "0:to_S3|90:to_S1";
Switch_2                    ↦ default_angle_deg    ↦ "0";
Switch_2                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S3: Connect S2, OUT, S4
Switch_3                    ↦ type                 ↦ SwitchWithDrive;
Switch_3                    ↦ located_in           ↦ S3;
Switch_3                    ↦ inlet_belt           ↦ Belt_S2_S3|Belt_S4_S3;
Switch_3                    ↦ outlet_straight      ↦ Belt_S3_S4;     # 0°
Switch_3                    ↦ outlet_divert_A      ↦ Belt_OUT_S3;    # 90°
Switch_3                    ↦ outlet_divert_B      ↦ Belt_S3_S2;     # 180°
Switch_3                    ↦ possible_angle_map   ↦ "0:to_S4|90:to_OUT|180:to_S2";
Switch_3                    ↦ default_angle_deg    ↦ "0";
Switch_3                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S4: Connects to S3, S6, S5, and FS2
Switch_4                    ↦ type                 ↦ SwitchWithDrive;
Switch_4                    ↦ located_in           ↦ S4;
Switch_4                    ↦ inlet_belt           ↦ Belt_S3_S4|Belt_S6_S4|Belt_S5_S4;
Switch_4                    ↦ outlet_straight      ↦ Belt_S4_S5;     # 0°
Switch_4                    ↦ outlet_divert_A      ↦ Belt_S4_FS2;    # 90°
Switch_4                    ↦ outlet_divert_B      ↦ Belt_S4_S6;     # 180°
Switch_4                    ↦ outlet_divert_C      ↦ Belt_S4_S3;     # 270°
Switch_4                    ↦ possible_angle_map   ↦ "0:to_S5|90:to_FS2|180:to_S6|270:to_S3";
Switch_4                    ↦ default_angle_deg    ↦ "0";
Switch_4                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S5: Connects to S4, S6, and S9
Switch_5                    ↦ type                 ↦ SwitchWithDrive;
Switch_5                    ↦ located_in           ↦ S5;
Switch_5                    ↦ inlet_belt           ↦ Belt_S4_S5|Belt_S6_S5|Belt_S9_S5;
Switch_5                    ↦ outlet_straight      ↦ Belt_S5_S6;     # 0°
Switch_5                    ↦ outlet_divert_A      ↦ Belt_S5_S4;     # 90°
Switch_5                    ↦ outlet_divert_B      ↦ Belt_S5_S9;     # 180°
Switch_5                    ↦ possible_angle_map   ↦ "0:to_S6|90:to_S4|180:to_S9";
Switch_5                    ↦ default_angle_deg    ↦ "0";
Switch_5                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S6: Connects to S7, S4, and S5
Switch_6                    ↦ type                 ↦ SwitchWithDrive;
Switch_6                    ↦ located_in           ↦ S6;
Switch_6                    ↦ inlet_belt           ↦ Belt_S7_S6|Belt_S4_S6|Belt_S5_S6;
Switch_6                    ↦ outlet_straight      ↦ Belt_S6_S4;     # 0°
Switch_6                    ↦ outlet_divert_A      ↦ Belt_S6_S5;     # 90°
Switch_6                    ↦ outlet_divert_B      ↦ Belt_S6_S7;     # 180°
Switch_6                    ↦ possible_angle_map   ↦ "0:to_S4|90:to_S5|180:to_S7";
Switch_6                    ↦ default_angle_deg    ↦ "0";
Switch_6                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S7: Connect to S8 and S6
Switch_7                    ↦ type                 ↦ SwitchWithDrive;
Switch_7                    ↦ located_in           ↦ S7;
Switch_7                    ↦ inlet_belt           ↦ Belt_S8_S7|Belt_S6_S7;
Switch_7                    ↦ outlet_straight      ↦ Belt_S7_S6;     # 0°
Switch_7                    ↦ outlet_divert_A      ↦ Belt_S7_S8;     # 90°
Switch_7                    ↦ possible_angle_map   ↦ "0:to_S6|90:to_S8";
Switch_7                    ↦ default_angle_deg    ↦ "0";
Switch_7                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S8: Connect to S10, S7, S9
Switch_8                    ↦ type                 ↦ SwitchWithDrive;
Switch_8                    ↦ located_in           ↦ S8;
Switch_8                    ↦ inlet_belt           ↦ Belt_S10_S8|Belt_S7_S8|Belt_S9_S8;
Switch_8                    ↦ outlet_straight      ↦ Belt_S8_S7;     # 0°
Switch_8                    ↦ outlet_divert_A      ↦ Belt_S8_S10;    # 90°
Switch_8                    ↦ outlet_divert_B      ↦ Belt_S8_S9;     # 180°
Switch_8                    ↦ possible_angle_map   ↦ "0:to_S7|90:to_S10|180:to_S9";
Switch_8                    ↦ default_angle_deg    ↦ "0";
Switch_8                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S9: Connect to S8 and S5
Switch_9                    ↦ type                 ↦ SwitchWithDrive;
Switch_9                    ↦ located_in           ↦ S9;
Switch_9                    ↦ inlet_belt           ↦ Belt_S8_S9|Belt_S5_S9;
Switch_9                    ↦ outlet_straight      ↦ Belt_S9_S5;     # 0°
Switch_9                    ↦ outlet_divert_A      ↦ Belt_S9_S8;     # 90°
Switch_9                    ↦ possible_angle_map   ↦ "0:to_S5|90:to_S8";
Switch_9                    ↦ default_angle_deg    ↦ "0";
Switch_9                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S10: Connect to S8, S1, FS1
Switch_10                   ↦ type                 ↦ SwitchWithDrive;
Switch_10                   ↦ located_in           ↦ S10;
Switch_10                   ↦ inlet_belt           ↦ Belt_S8_S10|Belt_S1_S10;
Switch_10                   ↦ outlet_straight      ↦ Belt_S10_S1;    # 0°
Switch_10                   ↦ outlet_divert_A      ↦ Belt_S10_S8;    # 90°
Switch_10                   ↦ outlet_divert_B      ↦ Belt_S10_FS1;   # 180°
Switch_10                   ↦ possible_angle_map   ↦ "0:to_S1|90:to_S8|180:to_FS1";
Switch_10                   ↦ default_angle_deg    ↦ "0";
Switch_10                   ↦ supports_action      ↦ rotate_switch_to_angle;

rotate_switch_to_angle      ↦ type                 ↦ Action;
rotate_switch_to_angle      ↦ target_type          ↦ SwitchWithDrive;
rotate_switch_to_angle      ↦ param_angle_deg_min  ↦ "0";
rotate_switch_to_angle      ↦ param_angle_deg_max  ↦ "270";
rotate_switch_to_angle      ↦ effect               ↦ "set_switch_angle & redirect_flow";

set_switch_angle            ↦ type                 ↦ Action;
set_switch_angle            ↦ target_type          ↦ SwitchWithDrive;
set_switch_angle            ↦ alias_of             ↦ rotate_switch_to_angle;

ACTION=
# —— Robot & handling ——
pick_and_place                 ↦ type                ↦ Action;
pick_and_place                 ↦ target_type         ↦ ArticulatedRobot;
pick_and_place                 ↦ affects_property    ↦ Bottle_{id}.position_xyz;
pick_and_place                 ↦ affects_property    ↦ Bottle_{id}.attached_to_robot;

pick_bottle_from_conveyor      ↦ type                ↦ Action; ↦ target_type ↦ ArticulatedRobot;
place_bottle_on_conveyor       ↦ type                ↦ Action; ↦ target_type ↦ ArticulatedRobot;
set_franka_joints              ↦ type                ↦ Action;

# —— Conveyors / switches ——
control_conveyor               ↦ type                ↦ Action; ↦ target_type ↦ ConveyorBelt;
set_switch_angle               ↦ type                ↦ Action; ↦ target_type ↦ SwitchWithDrive;
rotate_switch_to_angle         ↦ type                ↦ Action; ↦ target_type ↦ SwitchWithDrive;

# —— Filling transition——
conveyor_to_filling_transition ↦ type                ↦ Action;
conveyor_to_filling_transition ↦ target_type         ↦ ConveyorBelt;
conveyor_to_filling_transition ↦ valid_target_id     ↦ ["Belt_S10_FS1","Belt_S4_FS2"];
conveyor_to_filling_transition ↦ effect              ↦ "handover_to_filling & wait_ready";

# —— Sensing / Safety ——
read_barcode                   ↦ type                ↦ Action; ↦ target_type ↦ BarcodeScanner;
query_lightbarrier             ↦ type                ↦ Action; ↦ target_type ↦ LightBarrier;
toggle_stopper                 ↦ type                ↦ Action;

FRANKA = 
Franka_1                      has_type               ArticulatedRobot;
Franka_1                      located_at             S2;
Franka_1                      position_xyz           (1200, -900, 0);
Franka_1                      working_radius_mm      800;
Franka_1                      reach_zone             S2;
Franka_1                      reach_zone             S3;
Franka_1                      reach_zone             EB_BUFFER;
Franka_1                      reach_zone             PB_BUFFER;

Franka_1                      supports_action        pick_and_place;
Franka_1                      supports_action        pick_bottle_from_conveyor;
Franka_1                      supports_action        place_bottle_on_conveyor;
Franka_1                      supports_action        set_franka_joints;

PATCH = 
place_bottle_on_conveyor      ↦ interacts_with        ↦ Belt_EB_BUFFER_SLOT;
pick_bottle_from_conveyor     ↦ interacts_with        ↦ Belt_PB_BUFFER_SLOT;
place_bottle_on_conveyor      ↦ interacts_with        ↦ Belt_ENTRY_S1|Belt_S1_S2|Belt_S2_S3;
pick_bottle_from_conveyor     ↦ interacts_with        ↦ Belt_OUT_S3;
"""

ACTION_DESCRIPTION = """
# 🦾 Robot primitives
- grasp_bottle(robot_id="Franka_1", bottle_id=None)
- release_bottle(robot_id="Franka_1", bottle_id=None)
- fix_gripper_to_bottle(bottle_id=None)
- set_franka_joints(joints)
- move_bottle(bottle_id, x, y, z)
- pick_and_place(robot_id, bottle_id, x, y, z)
- pick_bottle_from_conveyor(robot_id, conveyor_id, bottle_id=None)
- place_bottle_on_conveyor(robot_id, conveyor_id, bottle_id=None)
- move_bottle_to_switch_hole(bottle_id, switch_id)

# 🔄 Conveyor control
- control_conveyor(conveyor_id, velocity)
- conveyor_to_filling_transition(bottle_id, conveyor_id, stopping_time)

# 🔀 Switch control
- set_switch_angle(switch_id, angle)
- rotate_switch_to_angle(switch_id, angle)

# 📡 Sensors
- read_barcode(scanner_id)
- query_lightbarrier(lb_id)

# 📋 Flow logic helpers
- is_bottle_on_destination(barcode_id)
- waiting_for_destination_feasible(barcode_id, barcode_signal)

# 🛑 Stoppers / safety interlocks
- toggle_stopper(stopper_id, engaged, direction="z")
"""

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
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge-base"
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
    "lambda": [0.001, 1.0, 0.1, 0.5],
    "mu": [1.0, 1.0, 1.0, 0.5],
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
    "max_token_limit": 1500,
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
        "assistant": AIMessage,
    }
}

# ========== Short-term memory configuration ==========
SHORT_TERM_MEMORY_DEFAULT_CFG = {
    "max_stm": 50,
    "stm_ttl": 600,
    "stm_db": str(KNOWLEDGE_BASE_DIR / "stm_index"),
    "vector_model": "all-MiniLM-L6-v2",
    "background_interval": 10,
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
    "procedure_db": str(KNOWLEDGE_BASE_DIR / "procedure_db"),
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
    Let's think step by step, and finish with 'Final Answer: ...'.
    
    """
)

PROMPTS_PATHS = [
            BASE_DIR/ "src"/ "agents_modules"/"cognition" / "prompts" / "prompts1.txt",
            BASE_DIR/ "src"/ "agents_modules"/"cognition"  / "prompts" / "prompts2.txt",
            BASE_DIR/ "src"/ "agents_modules"/"cognition"  / "prompts" / "prompts3.txt",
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
#                             Reflection pool
# ===================================================================
REFLECTION_POOL_DEFAULT_CFG ={
    "embedding_dim": 384,
    "model_name": "all-MiniLM-L6-v2",
}
# ===================================================================
#                             ...
# ===================================================================