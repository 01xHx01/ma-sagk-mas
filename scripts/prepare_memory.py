"""
@File: prepare_memory$.py
@Author: 10045
@Date: 2025/7/24
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio

# ========== Third-Party Packages ==========
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle,
)
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents.agent_langchain_benchmarks_full_stack import GeneralAgent
from config import ENVIRONMENT_LAYOUT
from src.schemas.memory_item import MemoryItem, MsgRole
# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging

setup_logging()
import logging
logger = logging.getLogger(__name__)

ZONE = """
# ==== I/O points (no aliases to buffers) ====
ENTRY                 ↦ type                ↦ EntryPoint;
ENTRY                 ↦ position_xy_mm      ↦ "[0, -1000]";
ENTRY                 ↦ description         ↦ "External feeder near Z1";

OUTLET_LEFT           ↦ type                ↦ ExitPoint;
OUTLET_LEFT           ↦ position_xy_mm      ↦ "[2500, -200]";
OUTLET_LEFT           ↦ description         ↦ "Left dispatch / default outlet";

OUTLET_RIGHT          ↦ type                ↦ ExitPoint;
OUTLET_RIGHT          ↦ position_xy_mm      ↦ "[2500,  200]";
OUTLET_RIGHT          ↦ description         ↦ "Right dispatch";

# ==== Main line core zones ====
Z1                    ↦ type                ↦ Zone;
Z1                    ↦ description         ↦ "Entry feeder zone";
Z1                    ↦ position_xy_mm      ↦ "[200, -800]";
Z1                    ↦ size_mm             ↦ "[500, 400]";
Z1                    ↦ has_entry_point     ↦ ENTRY;
Z1                    ↦ has_exit_point      ↦ Z2;

Z2                    ↦ type                ↦ Zone;
Z2                    ↦ description         ↦ "Router / barcode";
Z2                    ↦ position_xy_mm      ↦ "[700, -600]";
Z2                    ↦ size_mm             ↦ "[600, 500]";
Z2                    ↦ has_entry_point     ↦ Z1;
Z2                    ↦ has_exit_left       ↦ Z3;
Z2                    ↦ has_exit_right      ↦ Z4;

Z3                    ↦ type                ↦ Zone;
Z3                    ↦ description         ↦ "Branch to FS1";
Z3                    ↦ position_xy_mm      ↦ "[1200, -600]";
Z3                    ↦ size_mm             ↦ "[600, 500]";
Z3                    ↦ has_entry_point     ↦ Z2;

Z4                    ↦ type                ↦ Zone;
Z4                    ↦ description         ↦ "Branch to FS2";
Z4                    ↦ position_xy_mm      ↦ "[1200,  600]";
Z4                    ↦ size_mm             ↦ "[600, 500]";
Z4                    ↦ has_entry_point     ↦ Z2;

# ==== Stations upstream & returns ====
ZF1                   ↦ type                ↦ Zone;
ZF1                   ↦ description         ↦ "FillingStation_1_Upstream";
ZF1                   ↦ position_xy_mm      ↦ "[1650, -600]";
ZF1                   ↦ size_mm             ↦ "[600, 450]";
ZF1                   ↦ has_entry_point     ↦ Z3;
ZF1                   ↦ has_exit_point      ↦ ZRET1;

ZF2                   ↦ type                ↦ Zone;
ZF2                   ↦ description         ↦ "FillingStation_2_Upstream";
ZF2                   ↦ position_xy_mm      ↦ "[1650,  600]";
ZF2                   ↦ size_mm             ↦ "[600, 450]";
ZF2                   ↦ has_entry_point     ↦ Z4;
ZF2                   ↦ has_exit_point      ↦ ZRET2;

ZRET1                 ↦ type                ↦ Zone;
ZRET1                 ↦ description         ↦ "Return from FS1";
ZRET1                 ↦ position_xy_mm      ↦ "[2000, -600]";
ZRET1                 ↦ size_mm             ↦ "[500, 400]";
ZRET1                 ↦ has_exit_point      ↦ ZOUT;

ZRET2                 ↦ type                ↦ Zone;
ZRET2                 ↦ description         ↦ "Return from FS2";
ZRET2                 ↦ position_xy_mm      ↦ "[2000,  600]";
ZRET2                 ↦ size_mm             ↦ "[500, 400]";
ZRET2                 ↦ has_exit_point      ↦ ZOUT;

ZOUT                  ↦ type                ↦ Zone;
ZOUT                  ↦ description         ↦ "Common outlet before dispatch";
ZOUT                  ↦ position_xy_mm      ↦ "[2300, 0]";
ZOUT                  ↦ size_mm             ↦ "[600, 600]";
ZOUT                  ↦ has_exit_point      ↦ OUTLET_LEFT;
ZOUT                  ↦ has_exit_point      ↦ OUTLET_RIGHT;

# ==== Buffers (robot-only transfer; no belts to mainline) ====
EB_BUFFER              ↦ type                ↦ Zone;
EB_BUFFER              ↦ description         ↦ "Empty Bottle Buffer (left bottom)";
EB_BUFFER              ↦ position_xy_mm      ↦ "[-600, -1050]";
EB_BUFFER              ↦ size_mm             ↦ "[900, 260]";
EB_BUFFER              ↦ note                ↦ "No direct belt to Z1; handover by robot";

PB_BUFFER              ↦ type                ↦ Zone;
PB_BUFFER              ↦ description         ↦ "Product Buffer (right bottom)";
PB_BUFFER              ↦ position_xy_mm      ↦ "[2400, -1050]";
PB_BUFFER              ↦ size_mm             ↦ "[900, 260]";
PB_BUFFER              ↦ note                ↦ "No direct belt from ZOUT; handover by robot";

# ==== Connectivity (graph checks, physical belts where applicable) ====
ENTRY                 ↦ connected_to        ↦ Z1;
ENTRY                 ↦ distance_mm         ↦ "200";
Z1                    ↦ connected_to        ↦ Z2;
Z1                    ↦ distance_mm         ↦ "500";
Z2                    ↦ connected_to        ↦ Z3;
Z2                    ↦ distance_mm         ↦ "500";
Z2                    ↦ connected_to        ↦ Z4;
Z2                    ↦ distance_mm         ↦ "500";
Z3                    ↦ connected_to        ↦ ZF1;
Z3                    ↦ distance_mm         ↦ "450";
Z4                    ↦ connected_to        ↦ ZF2;
Z4                    ↦ distance_mm         ↦ "450";
ZF1                   ↦ connected_to        ↦ ZRET1;
ZF1                   ↦ distance_mm         ↦ "500";
ZF2                   ↦ connected_to        ↦ ZRET2;
ZF2                   ↦ distance_mm         ↦ "500";
ZRET1                 ↦ connected_to        ↦ ZOUT;
ZRET1                 ↦ distance_mm         ↦ "400";
ZRET2                 ↦ connected_to        ↦ ZOUT;
ZRET2                 ↦ distance_mm         ↦ "400";
ZOUT                  ↦ connected_to        ↦ OUTLET_LEFT;
ZOUT                  ↦ distance_mm         ↦ "300";
ZOUT                  ↦ connected_to        ↦ OUTLET_RIGHT;
ZOUT                  ↦ distance_mm         ↦ "300";
"""

CONVEYOR = """
# ==== Entry → Router ====
Belt_ENTRY_Z1              ↦ type                 ↦ ConveyorBelt;
Belt_ENTRY_Z1              ↦ description          ↦ "Feeder to Z1";
Belt_ENTRY_Z1              ↦ located_between      ↦ "ENTRY|Z1";
Belt_ENTRY_Z1              ↦ length_mm            ↦ "200";
Belt_ENTRY_Z1              ↦ default_speed_mps    ↦ "0.50";
Belt_ENTRY_Z1              ↦ supports_action      ↦ control_conveyor;

Belt_Z1_Z2                 ↦ type                 ↦ ConveyorBelt;
Belt_Z1_Z2                 ↦ description          ↦ "Mainline Z1→Z2";
Belt_Z1_Z2                 ↦ located_between      ↦ "Z1|Z2";
Belt_Z1_Z2                 ↦ length_mm            ↦ "500";
Belt_Z1_Z2                 ↦ default_speed_mps    ↦ "0.60";
Belt_Z1_Z2                 ↦ supports_action      ↦ control_conveyor;
Belt_Z1_Z2                 ↦ downstream_switch    ↦ Switch_Z2_Fork;

# ==== Router → Branches ====
Belt_Z2_Z3                 ↦ type                 ↦ ConveyorBelt;
Belt_Z2_Z3                 ↦ located_between      ↦ "Z2|Z3";
Belt_Z2_Z3                 ↦ length_mm            ↦ "500";
Belt_Z2_Z3                 ↦ default_speed_mps    ↦ "0.60";
Belt_Z2_Z3                 ↦ supports_action      ↦ control_conveyor;
Belt_Z2_Z3                 ↦ upstream_switch      ↦ Switch_Z2_Fork;
Belt_Z2_Z3                 ↦ downstream_switch    ↦ Switch_FS1_In;

Belt_Z2_Z4                 ↦ type                 ↦ ConveyorBelt;
Belt_Z2_Z4                 ↦ located_between      ↦ "Z2|Z4";
Belt_Z2_Z4                 ↦ length_mm            ↦ "500";
Belt_Z2_Z4                 ↦ default_speed_mps    ↦ "0.60";
Belt_Z2_Z4                 ↦ supports_action      ↦ control_conveyor;
Belt_Z2_Z4                 ↦ upstream_switch      ↦ Switch_Z2_Fork;
Belt_Z2_Z4                 ↦ downstream_switch    ↦ Switch_FS2_In;

# ==== Branch → FS upstream ====
Belt_Z3_ZF1                ↦ type                 ↦ ConveyorBelt;
Belt_Z3_ZF1                ↦ located_between      ↦ "Z3|ZF1";
Belt_Z3_ZF1                ↦ length_mm            ↦ "450";
Belt_Z3_ZF1                ↦ default_speed_mps    ↦ "0.55";
Belt_Z3_ZF1                ↦ supports_action      ↦ control_conveyor;
Belt_Z3_ZF1                ↦ upstream_switch      ↦ Switch_FS1_In;
Belt_Z3_ZF1                ↦ has_lightbarrier     ↦ LB_FS1_In;

Belt_Z4_ZF2                ↦ type                 ↦ ConveyorBelt;
Belt_Z4_ZF2                ↦ located_between      ↦ "Z4|ZF2";
Belt_Z4_ZF2                ↦ length_mm            ↦ "450";
Belt_Z4_ZF2                ↦ default_speed_mps    ↦ "0.55";
Belt_Z4_ZF2                ↦ supports_action      ↦ control_conveyor;
Belt_Z4_ZF2                ↦ upstream_switch      ↦ Switch_FS2_In;
Belt_Z4_ZF2                ↦ has_lightbarrier     ↦ LB_FS2_In;

# ==== FS upstream → returns → common outlet ====
Belt_ZF1_RET1              ↦ type                 ↦ ConveyorBelt;
Belt_ZF1_RET1              ↦ located_between      ↦ "ZF1|ZRET1";
Belt_ZF1_RET1              ↦ length_mm            ↦ "500";
Belt_ZF1_RET1              ↦ default_speed_mps    ↦ "0.55";
Belt_ZF1_RET1              ↦ supports_action      ↦ control_conveyor;
Belt_ZF1_RET1              ↦ has_lightbarrier     ↦ LB_RET1_Out;

Belt_ZF2_RET2              ↦ type                 ↦ ConveyorBelt;
Belt_ZF2_RET2              ↦ located_between      ↦ "ZF2|ZRET2";
Belt_ZF2_RET2              ↦ length_mm            ↦ "500";
Belt_ZF2_RET2              ↦ default_speed_mps    ↦ "0.55";
Belt_ZF2_RET2              ↦ supports_action      ↦ control_conveyor;
Belt_ZF2_RET2              ↦ has_lightbarrier     ↦ LB_RET2_Out;

Belt_RET1_ZOUT             ↦ type                 ↦ ConveyorBelt;
Belt_RET1_ZOUT             ↦ located_between      ↦ "ZRET1|ZOUT";
Belt_RET1_ZOUT             ↦ length_mm            ↦ "400";
Belt_RET1_ZOUT             ↦ default_speed_mps    ↦ "0.50";
Belt_RET1_ZOUT             ↦ supports_action      ↦ control_conveyor;
Belt_RET1_ZOUT             ↦ downstream_switch    ↦ Switch_OUT_Merge;

Belt_RET2_ZOUT             ↦ type                 ↦ ConveyorBelt;
Belt_RET2_ZOUT             ↦ located_between      ↦ "ZRET2|ZOUT";
Belt_RET2_ZOUT             ↦ length_mm            ↦ "400";
Belt_RET2_ZOUT             ↦ default_speed_mps    ↦ "0.50";
Belt_RET2_ZOUT             ↦ supports_action      ↦ control_conveyor;
Belt_RET2_ZOUT             ↦ downstream_switch    ↦ Switch_OUT_Merge;

# ==== Common outlet → dispatch (external) ====
Belt_ZOUT_OUTLET_L         ↦ type                 ↦ ConveyorBelt;
Belt_ZOUT_OUTLET_L         ↦ located_between      ↦ "ZOUT|OUTLET_LEFT";
Belt_ZOUT_OUTLET_L         ↦ length_mm            ↦ "300";
Belt_ZOUT_OUTLET_L         ↦ default_speed_mps    ↦ "0.45";
Belt_ZOUT_OUTLET_L         ↦ supports_action      ↦ control_conveyor;

Belt_ZOUT_OUTLET_R         ↦ type                 ↦ ConveyorBelt;
Belt_ZOUT_OUTLET_R         ↦ located_between      ↦ "ZOUT|OUTLET_RIGHT";
Belt_ZOUT_OUTLET_R         ↦ length_mm            ↦ "300";
Belt_ZOUT_OUTLET_R         ↦ default_speed_mps    ↦ "0.45";
Belt_ZOUT_OUTLET_R         ↦ supports_action      ↦ control_conveyor;

# ==== Buffer slots (robot-only conveyors; speed normally 0) ====
Belt_EB_BUFFER_SLOT        ↦ type                 ↦ ConveyorBelt;
Belt_EB_BUFFER_SLOT        ↦ description          ↦ "Robot place/pick slot on Empty Bottle Buffer";
Belt_EB_BUFFER_SLOT        ↦ located_in           ↦ EB_BUFFER;
Belt_EB_BUFFER_SLOT        ↦ length_mm            ↦ "800";
Belt_EB_BUFFER_SLOT        ↦ default_speed_mps    ↦ "0.00";
Belt_EB_BUFFER_SLOT        ↦ supports_action      ↦ control_conveyor;

Belt_PB_BUFFER_SLOT        ↦ type                 ↦ ConveyorBelt;
Belt_PB_BUFFER_SLOT        ↦ description          ↦ "Robot place/pick slot on Product Buffer";
Belt_PB_BUFFER_SLOT        ↦ located_in           ↦ PB_BUFFER;
Belt_PB_BUFFER_SLOT        ↦ length_mm            ↦ "800";
Belt_PB_BUFFER_SLOT        ↦ default_speed_mps    ↦ "0.00";
Belt_PB_BUFFER_SLOT        ↦ supports_action      ↦ control_conveyor;
"""

SWITCH = """
# Z2 router (left→Z3 / right→Z4)
Switch_Z2_Fork            ↦ type                 ↦ SwitchWithDrive;
Switch_Z2_Fork            ↦ located_in           ↦ Z2;
Switch_Z2_Fork            ↦ inlet_belt           ↦ Belt_Z1_Z2;
Switch_Z2_Fork            ↦ outlet_left          ↦ Belt_Z2_Z3;
Switch_Z2_Fork            ↦ outlet_right         ↦ Belt_Z2_Z4;
Switch_Z2_Fork            ↦ possible_angle_map   ↦ "0:left|90:right";
Switch_Z2_Fork            ↦ default_angle_deg    ↦ "0";
Switch_Z2_Fork            ↦ supports_action      ↦ rotate_switch_to_angle;

# FS1 entrance switch (divert into FS1)
Switch_FS1_In             ↦ type                 ↦ SwitchWithDrive;
Switch_FS1_In             ↦ located_in           ↦ Z3;
Switch_FS1_In             ↦ inlet_belt           ↦ Belt_Z2_Z3;
Switch_FS1_In             ↦ outlet_straight      ↦ Belt_Z3_ZF1;
Switch_FS1_In             ↦ outlet_divert_A      ↦ Belt_Z3_ZF1;
Switch_FS1_In             ↦ possible_angle_map   ↦ "0:straight|45:FS1";
Switch_FS1_In             ↦ default_angle_deg    ↦ "0";
Switch_FS1_In             ↦ supports_action      ↦ rotate_switch_to_angle;

# FS2 entrance switch (divert into FS2)
Switch_FS2_In             ↦ type                 ↦ SwitchWithDrive;
Switch_FS2_In             ↦ located_in           ↦ Z4;
Switch_FS2_In             ↦ inlet_belt           ↦ Belt_Z2_Z4;
Switch_FS2_In             ↦ outlet_straight      ↦ Belt_Z4_ZF2;
Switch_FS2_In             ↦ outlet_divert_A      ↦ Belt_Z4_ZF2;
Switch_FS2_In             ↦ possible_angle_map   ↦ "0:straight|45:FS2";
Switch_FS2_In             ↦ default_angle_deg    ↦ "0";
Switch_FS2_In             ↦ supports_action      ↦ rotate_switch_to_angle;

# Merge & dispatch (ZOUT → left/right)
Switch_OUT_Merge          ↦ type                 ↦ SwitchWithDrive;
Switch_OUT_Merge          ↦ located_in           ↦ ZOUT;
Switch_OUT_Merge          ↦ inlet_belt           ↦ Belt_RET1_ZOUT;
Switch_OUT_Merge          ↦ outlet_straight      ↦ Belt_ZOUT_OUTLET_L;
Switch_OUT_Merge          ↦ outlet_divert_A      ↦ Belt_ZOUT_OUTLET_R;
Switch_OUT_Merge          ↦ possible_angle_map   ↦ "0:left|90:right";
Switch_OUT_Merge          ↦ default_angle_deg    ↦ "0";
Switch_OUT_Merge          ↦ supports_action      ↦ rotate_switch_to_angle;

# Generic action specs
rotate_switch_to_angle    ↦ type                 ↦ Action;
rotate_switch_to_angle    ↦ target_type          ↦ SwitchWithDrive;
rotate_switch_to_angle    ↦ param_angle_deg_min  ↦ "0";
rotate_switch_to_angle    ↦ param_angle_deg_max  ↦ "90";
rotate_switch_to_angle    ↦ effect               ↦ "set_switch_angle & redirect_flow";

set_switch_angle          ↦ type                 ↦ Action;
set_switch_angle          ↦ target_type          ↦ SwitchWithDrive;
set_switch_angle          ↦ alias_of             ↦ rotate_switch_to_angle;
"""

BARCODE = """
BCS_Z2_Router             ↦ type                  ↦ BarcodeScanner;
BCS_Z2_Router             ↦ located_in            ↦ Z2;
BCS_Z2_Router             ↦ monitors_belt         ↦ Belt_Z1_Z2;
BCS_Z2_Router             ↦ controls_switch       ↦ Switch_Z2_Fork;
BCS_Z2_Router             ↦ supports_action       ↦ read_barcode;
BCS_Z2_Router             ↦ default_state         ↦ "idle";

LB_FS1_In                 ↦ type                  ↦ LightBarrier;
LB_FS1_In                 ↦ located_in            ↦ ZF1;
LB_FS1_In                 ↦ monitors_belt         ↦ Belt_Z3_ZF1;
LB_FS1_In                 ↦ supports_action       ↦ query_lightbarrier;

LB_FS2_In                 ↦ type                  ↦ LightBarrier;
LB_FS2_In                 ↦ located_in            ↦ ZF2;
LB_FS2_In                 ↦ monitors_belt         ↦ Belt_Z4_ZF2;
LB_FS2_In                 ↦ supports_action       ↦ query_lightbarrier;

LB_RET1_Out               ↦ type                  ↦ LightBarrier;
LB_RET1_Out               ↦ located_in            ↦ ZRET1;
LB_RET1_Out               ↦ monitors_belt         ↦ Belt_ZF1_RET1;
LB_RET1_Out               ↦ supports_action       ↦ query_lightbarrier;

LB_RET2_Out               ↦ type                  ↦ LightBarrier;
LB_RET2_Out               ↦ located_in            ↦ ZRET2;
LB_RET2_Out               ↦ monitors_belt         ↦ Belt_ZF2_RET2;
LB_RET2_Out               ↦ supports_action       ↦ query_lightbarrier;

LB_OUT_MergeBlock         ↦ type                  ↦ LightBarrier;
LB_OUT_MergeBlock         ↦ located_in            ↦ ZOUT;
LB_OUT_MergeBlock         ↦ monitors_belt         ↦ Belt_RET1_ZOUT;
LB_OUT_MergeBlock         ↦ supports_action       ↦ query_lightbarrier;
LB_OUT_MergeBlock         ↦ default_state         ↦ "no_object";
"""

ACTION="""
# —— Robot & handling ——
pick_and_place                 ↦ type                ↦ Action;
pick_and_place                 ↦ target_type         ↦ ArticulatedRobot;
pick_and_place                 ↦ affects_property    ↦ Bottle_{id}.position_xyz;
pick_and_place                 ↦ affects_property    ↦ Bottle_{id}.attached_to_robot;

pick_bottle_from_conveyor      ↦ type                ↦ Action;
pick_bottle_from_conveyor      ↦ target_type         ↦ ArticulatedRobot;
place_bottle_on_conveyor       ↦ type                ↦ Action;
place_bottle_on_conveyor       ↦ target_type         ↦ ArticulatedRobot;

set_franka_joints              ↦ type                ↦ Action;

# —— Conveyors / switches ——
control_conveyor               ↦ type                ↦ Action;
control_conveyor               ↦ target_type         ↦ ConveyorBelt;
set_switch_angle               ↦ type                ↦ Action;
rotate_switch_to_angle         ↦ type                ↦ Action;

# —— Filling transition (restricted) ——
conveyor_to_filling_transition ↦ type                ↦ Action;
conveyor_to_filling_transition ↦ target_type         ↦ ConveyorBelt;
conveyor_to_filling_transition ↦ valid_target_id     ↦ ["Belt_Z3_ZF1","Belt_Z4_ZF2"];
conveyor_to_filling_transition ↦ effect              ↦ "handover_to_filling & wait_ready";

# —— Sensing ——
read_barcode                   ↦ type                ↦ Action;
read_barcode                   ↦ target_type         ↦ BarcodeScanner;
query_lightbarrier             ↦ type                ↦ Action;
query_lightbarrier             ↦ target_type         ↦ LightBarrier;

# —— Safety ——
toggle_stopper                 ↦ type                ↦ Action;
"""

FRANKA = """
Franka_1                      has_type               ArticulatedRobot;
Franka_1                      located_at             Z1;
Franka_1                      position_xyz           (200, -800, 0);
Franka_1                      working_radius_mm      800;
Franka_1                      reach_zone             Z1;
Franka_1                      reach_zone             ZOUT;
Franka_1                      reach_zone             EB_BUFFER;
Franka_1                      reach_zone             PB_BUFFER;

Franka_1                      supports_action        pick_and_place;
Franka_1                      supports_action        pick_bottle_from_conveyor;
Franka_1                      supports_action        place_bottle_on_conveyor;
Franka_1                      supports_action        set_franka_joints;
"""

LOGIC="""
# — Routing by barcode at Z2 —
R01  requires_state  read_barcode(BCS_Z2_Router) in {"FS1","F1"} → action rotate_switch_to_angle(Switch_Z2_Fork, 0);
R02  requires_state  read_barcode(BCS_Z2_Router) in {"FS2","F2"} → action rotate_switch_to_angle(Switch_Z2_Fork, 90);

# — FS entrance handling —
R10  on_event        LB_FS1_In.triggered  → action conveyor_to_filling_transition(bottle_id=1, conveyor_id="Belt_Z3_ZF1", stopping_time=2.0);
R11  on_event        LB_FS2_In.triggered  → action conveyor_to_filling_transition(bottle_id=1, conveyor_id="Belt_Z4_ZF2", stopping_time=2.0);

# — Return & dispatch —
R20  requires_state  Switch_OUT_Merge.current_angle = 0 → allow_action control_conveyor(Belt_ZOUT_OUTLET_L, >0);

# — Safety & jams —
S01  forbid_action   rotate_switch_to_angle when LB_OUT_MergeBlock = TRUE;
# Robot I/O interlocks: stop target conveyor before pick/place at interfaces
S20  require_action  control_conveyor(Belt_ENTRY_Z1, 0)      before place_bottle_on_conveyor(conveyor_id=Belt_ENTRY_Z1);
S21  require_action  control_conveyor(Belt_EB_BUFFER_SLOT,0) before pick_bottle_from_conveyor(conveyor_id=Belt_EB_BUFFER_SLOT);
S22  require_action  control_conveyor(Belt_ZOUT_OUTLET_L, 0) before pick_bottle_from_conveyor(conveyor_id=Belt_ZOUT_OUTLET_L);
S23  require_action  control_conveyor(Belt_PB_BUFFER_SLOT,0) before place_bottle_on_conveyor(conveyor_id=Belt_PB_BUFFER_SLOT);

# — Jam clearing & handover to PB buffer —
R40  on_event        LB_OUT_MergeBlock == TRUE → action pick_bottle_from_conveyor(Franka_1, conveyor_id=Belt_ZOUT_OUTLET_L);
R41  after_action    pick_bottle_from_conveyor → action place_bottle_on_conveyor(Franka_1, conveyor_id=Belt_PB_BUFFER_SLOT);
"""

PATCH = """
place_bottle_on_conveyor     ↦ interacts_with        ↦ Belt_EB_BUFFER_SLOT;
pick_bottle_from_conveyor    ↦ interacts_with        ↦ Belt_PB_BUFFER_SLOT;
place_bottle_on_conveyor     ↦ interacts_with        ↦ Belt_ENTRY_Z1|Belt_Z1_Z2;
pick_bottle_from_conveyor    ↦ interacts_with        ↦ Belt_ZOUT_OUTLET_L|Belt_ZOUT_OUTLET_R;
"""

BACKGROUND = """
ZONE =
# ==== I/O points ====
ENTRY                      ↦ type                ↦ EntryPoint;
ENTRY                      ↦ position_xy_mm      ↦ "[920, -1080]";
ENTRY                      ↦ description         ↦ "External feeder to S1";

OUT_S3                     ↦ type                ↦ ExitPoint;
OUT_S3                     ↦ position_xy_mm      ↦ "[1550, -900]";
OUT_S3                     ↦ description         ↦ "External outlet below S3";

# ==== Graph nodes (Switch_1 … Switch_10 对应物理圆点) ====
S1                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1050, -700]"; ↦ description ↦ "Switch_1 node";
S2                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1250, -700]"; ↦ description ↦ "Switch_2 node";
S3                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1550, -650]"; ↦ description ↦ "Switch_3 node";
S4                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[2050, -300]"; ↦ description ↦ "Switch_4 node";
S5                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1750,  150]"; ↦ description ↦ "Switch_5 node";
S6                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1650, -250]"; ↦ description ↦ "Switch_6 node";
S7                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1350, -250]"; ↦ description ↦ "Switch_7 node";
S8                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1150, -300]"; ↦ description ↦ "Switch_8 node";
S9                         ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[1350,  150]"; ↦ description ↦ "Switch_9 node";
S10                        ↦ type                ↦ Zone; ↦ position_xy_mm ↦ "[900,  -300]"; ↦ description ↦ "Switch_10 node";

# ==== Stations / Workstation ====
FS1_UP                     ↦ type                ↦ Zone;
FS1_UP                     ↦ description         ↦ "Filling Station 1 upstream";
FS1_UP                     ↦ position_xy_mm      ↦ "[1000,  220]";
FS1_UP                     ↦ size_mm             ↦ "[520, 300]";

FS2_UP                     ↦ type                ↦ Zone;
FS2_UP                     ↦ description         ↦ "Filling Station 2 upstream";
FS2_UP                     ↦ position_xy_mm      ↦ "[1950,  220]";
FS2_UP                     ↦ size_mm             ↦ "[520, 300]";

WKS                        ↦ type                ↦ Zone;
WKS                        ↦ description         ↦ "Workstation (center top)";
WKS                        ↦ position_xy_mm      ↦ "[1350,  260]";
WKS                        ↦ size_mm             ↦ "[420, 250]";

# ==== Buffers (robot handover only) ====
EB_BUFFER                  ↦ type                ↦ Zone;
EB_BUFFER                  ↦ description         ↦ "Empty Bottle Buffer";
EB_BUFFER                  ↦ position_xy_mm      ↦ "[700,  -1180]";
EB_BUFFER                  ↦ size_mm             ↦ "[900, 260]";
EB_BUFFER                  ↦ note                ↦ "Robot handover only";

PB_BUFFER                  ↦ type                ↦ Zone;
PB_BUFFER                  ↦ description         ↦ "Product Buffer";
PB_BUFFER                  ↦ position_xy_mm      ↦ "[1850, -1180]";
PB_BUFFER                  ↦ size_mm             ↦ "[900, 260]";
PB_BUFFER                  ↦ note                ↦ "Robot handover only";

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

# S2：连接 S1、S3
Switch_2                    ↦ type                 ↦ SwitchWithDrive;
Switch_2                    ↦ located_in           ↦ S2;
Switch_2                    ↦ inlet_belt           ↦ Belt_S1_S2|Belt_S3_S2;
Switch_2                    ↦ outlet_straight      ↦ Belt_S2_S3;     # 0°
Switch_2                    ↦ outlet_divert_A      ↦ Belt_S2_S1;     # 90°
Switch_2                    ↦ possible_angle_map   ↦ "0:to_S3|90:to_S1";
Switch_2                    ↦ default_angle_deg    ↦ "0";
Switch_2                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S3：连接 S2、OUT、S4
Switch_3                    ↦ type                 ↦ SwitchWithDrive;
Switch_3                    ↦ located_in           ↦ S3;
Switch_3                    ↦ inlet_belt           ↦ Belt_S2_S3|Belt_S4_S3;
Switch_3                    ↦ outlet_straight      ↦ Belt_S3_S4;     # 0°
Switch_3                    ↦ outlet_divert_A      ↦ Belt_OUT_S3;    # 90°
Switch_3                    ↦ outlet_divert_B      ↦ Belt_S3_S2;     # 180°
Switch_3                    ↦ possible_angle_map   ↦ "0:to_S4|90:to_OUT|180:to_S2";
Switch_3                    ↦ default_angle_deg    ↦ "0";
Switch_3                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S4：连接 S3、S6、S5、FS2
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

# S5：连接 S4、S6、S9
Switch_5                    ↦ type                 ↦ SwitchWithDrive;
Switch_5                    ↦ located_in           ↦ S5;
Switch_5                    ↦ inlet_belt           ↦ Belt_S4_S5|Belt_S6_S5|Belt_S9_S5;
Switch_5                    ↦ outlet_straight      ↦ Belt_S5_S6;     # 0°
Switch_5                    ↦ outlet_divert_A      ↦ Belt_S5_S4;     # 90°
Switch_5                    ↦ outlet_divert_B      ↦ Belt_S5_S9;     # 180°
Switch_5                    ↦ possible_angle_map   ↦ "0:to_S6|90:to_S4|180:to_S9";
Switch_5                    ↦ default_angle_deg    ↦ "0";
Switch_5                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S6：连接 S7、S4、S5
Switch_6                    ↦ type                 ↦ SwitchWithDrive;
Switch_6                    ↦ located_in           ↦ S6;
Switch_6                    ↦ inlet_belt           ↦ Belt_S7_S6|Belt_S4_S6|Belt_S5_S6;
Switch_6                    ↦ outlet_straight      ↦ Belt_S6_S4;     # 0°
Switch_6                    ↦ outlet_divert_A      ↦ Belt_S6_S5;     # 90°
Switch_6                    ↦ outlet_divert_B      ↦ Belt_S6_S7;     # 180°
Switch_6                    ↦ possible_angle_map   ↦ "0:to_S4|90:to_S5|180:to_S7";
Switch_6                    ↦ default_angle_deg    ↦ "0";
Switch_6                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S7：连接 S8、S6
Switch_7                    ↦ type                 ↦ SwitchWithDrive;
Switch_7                    ↦ located_in           ↦ S7;
Switch_7                    ↦ inlet_belt           ↦ Belt_S8_S7|Belt_S6_S7;
Switch_7                    ↦ outlet_straight      ↦ Belt_S7_S6;     # 0°
Switch_7                    ↦ outlet_divert_A      ↦ Belt_S7_S8;     # 90°
Switch_7                    ↦ possible_angle_map   ↦ "0:to_S6|90:to_S8";
Switch_7                    ↦ default_angle_deg    ↦ "0";
Switch_7                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S8：连接 S10、S7、S9
Switch_8                    ↦ type                 ↦ SwitchWithDrive;
Switch_8                    ↦ located_in           ↦ S8;
Switch_8                    ↦ inlet_belt           ↦ Belt_S10_S8|Belt_S7_S8|Belt_S9_S8;
Switch_8                    ↦ outlet_straight      ↦ Belt_S8_S7;     # 0°
Switch_8                    ↦ outlet_divert_A      ↦ Belt_S8_S10;    # 90°
Switch_8                    ↦ outlet_divert_B      ↦ Belt_S8_S9;     # 180°
Switch_8                    ↦ possible_angle_map   ↦ "0:to_S7|90:to_S10|180:to_S9";
Switch_8                    ↦ default_angle_deg    ↦ "0";
Switch_8                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S9：连接 S8、S5
Switch_9                    ↦ type                 ↦ SwitchWithDrive;
Switch_9                    ↦ located_in           ↦ S9;
Switch_9                    ↦ inlet_belt           ↦ Belt_S8_S9|Belt_S5_S9;
Switch_9                    ↦ outlet_straight      ↦ Belt_S9_S5;     # 0°
Switch_9                    ↦ outlet_divert_A      ↦ Belt_S9_S8;     # 90°
Switch_9                    ↦ possible_angle_map   ↦ "0:to_S5|90:to_S8";
Switch_9                    ↦ default_angle_deg    ↦ "0";
Switch_9                    ↦ supports_action      ↦ rotate_switch_to_angle;

# S10：连接 S8、S1、FS1
Switch_10                   ↦ type                 ↦ SwitchWithDrive;
Switch_10                   ↦ located_in           ↦ S10;
Switch_10                   ↦ inlet_belt           ↦ Belt_S8_S10|Belt_S1_S10;
Switch_10                   ↦ outlet_straight      ↦ Belt_S10_S1;    # 0°
Switch_10                   ↦ outlet_divert_A      ↦ Belt_S10_S8;    # 90°
Switch_10                   ↦ outlet_divert_B      ↦ Belt_S10_FS1;   # 180°
Switch_10                   ↦ possible_angle_map   ↦ "0:to_S1|90:to_S8|180:to_FS1";
Switch_10                   ↦ default_angle_deg    ↦ "0";
Switch_10                   ↦ supports_action      ↦ rotate_switch_to_angle;

# —— 通用动作 —— 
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

SEMANTIC_ITEMS = [

    # 1) Scene overview
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="env_knowledge",
        context="MyJoghurt layout v1",
        content=(
            "MyJoghurt cell: bottles run ENTRY→Z1→Z2. At Z2, a fork routes to Z3/FS1 or Z4/FS2. "
            "Each station has an upstream zone (ZF1/ZF2) and returns via ZRET1/ZRET2 to a common outlet zone ZOUT, "
            "then dispatches by Switch_OUT_Merge to OUTLET_LEFT/RIGHT. Empty/Product buffers (EB_BUFFER/PB_BUFFER) "
            "are NOT belt-connected; robot handles all handoffs."
        ),
        meta={
            "intent": "store_topology_summary",
            "importance": 0.95, "relevance": 0.95, "transfer": 0.9, "scarcity": 0.9,
            "entities": ["ENTRY","Z1","Z2","Z3","Z4","ZF1","ZF2","ZRET1","ZRET2","ZOUT","OUTLET_LEFT","OUTLET_RIGHT",
                         "EB_BUFFER","PB_BUFFER","Franka_1"]
        }
    ),

    # 2) Belt+switch graph essentials
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="env_topology",
        context="Belts and switches",
        content=(
            "Physical belts: ENTRY→Z1 (Belt_ENTRY_Z1), Z1→Z2 (Belt_Z1_Z2). "
            "Z2 fork (Switch_Z2_Fork): left→Z3 via Belt_Z2_Z3, right→Z4 via Belt_Z2_Z4. "
            "FS approaches: Z3→ZF1 (Belt_Z3_ZF1, via Switch_FS1_In), Z4→ZF2 (Belt_Z4_ZF2, via Switch_FS2_In). "
            "Returns: ZF1→ZRET1 (Belt_ZF1_RET1), ZF2→ZRET2 (Belt_ZF2_RET2), then ZRET{1,2}→ZOUT via Belt_RET{1,2}_ZOUT. "
            "Dispatch: ZOUT→OUTLET_LEFT (Belt_ZOUT_OUTLET_L) or →OUTLET_RIGHT (Belt_ZOUT_OUTLET_R) via Switch_OUT_Merge."
        ),
        meta={
            "intent": "store_routable_graph",
            "importance": 0.9, "relevance": 0.95, "transfer": 0.95, "scarcity": 0.8,
            "entities": ["Belt_ENTRY_Z1","Belt_Z1_Z2","Switch_Z2_Fork","Belt_Z2_Z3","Belt_Z2_Z4",
                         "Switch_FS1_In","Belt_Z3_ZF1","Switch_FS2_In","Belt_Z4_ZF2",
                         "Belt_ZF1_RET1","Belt_ZF2_RET2","Belt_RET1_ZOUT","Belt_RET2_ZOUT",
                         "Switch_OUT_Merge","Belt_ZOUT_OUTLET_L","Belt_ZOUT_OUTLET_R"]
        }
    ),

    # 3) Robot-only handoff policy
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="policy",
        context="Handoff constraints",
        content=(
            "Buffers are robot-only interfaces: EB_BUFFER↔mainline and ZOUT↔PB_BUFFER have no direct belts. "
            "All loading/unloading is performed by Franka_1 with stop-before-pick/place interlocks on the target belt. "
            "Use EB/PB buffer slots (zero-speed conveyors) as the robot interaction points."
        ),
        meta={
            "intent": "store_handoff_policy",
            "importance": 0.95, "relevance": 0.9, "transfer": 0.85, "scarcity": 0.9,
            "entities": ["Franka_1","EB_BUFFER","PB_BUFFER","Belt_EB_BUFFER_SLOT","Belt_PB_BUFFER_SLOT",
                         "Belt_ENTRY_Z1","Belt_ZOUT_OUTLET_L","Belt_ZOUT_OUTLET_R"]
        }
    ),

    # 4) Routing logic by barcode & station transition
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="routing_logic",
        context="Z2 barcode + FS transition",
        content=(
            "At Z2, barcode (BCS_Z2_Router) decides fork angle: {FS1/F1}→Switch_Z2_Fork(0°) to Z3; "
            "{FS2/F2}→Switch_Z2_Fork(90°) to Z4. Station handover is only allowed on approach belts: "
            "conveyor_to_filling_transition valid targets = {Belt_Z3_ZF1, Belt_Z4_ZF2}. "
            "Arrival LB sensors (LB_FS1_In / LB_FS2_In) trigger the transition with a short stop time."
        ),
        meta={
            "intent": "store_routing_policy",
            "importance": 0.9, "relevance": 0.9, "transfer": 0.9, "scarcity": 0.85,
            "entities": ["BCS_Z2_Router","Switch_Z2_Fork","LB_FS1_In","LB_FS2_In",
                         "Belt_Z3_ZF1","Belt_Z4_ZF2","conveyor_to_filling_transition"]
        }
    ),

    # 5) Return & dispatch logic (+ jam handling)
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="dispatch_logic",
        context="Return path and jam rules",
        content=(
            "After filling: ZF1→ZRET1 or ZF2→ZRET2→ZOUT. Switch_OUT_Merge directs to OUTLET_LEFT (0°) "
            "or OUTLET_RIGHT (90°). If LB_OUT_MergeBlock indicates blockage, stop belts and request "
            "Franka_1 to pick from Belt_ZOUT_OUTLET_L and place onto Belt_PB_BUFFER_SLOT."
        ),
        meta={
            "intent": "store_return_dispatch",
            "importance": 0.85, "relevance": 0.9, "transfer": 0.85, "scarcity": 0.8,
            "entities": ["ZRET1","ZRET2","ZOUT","Switch_OUT_Merge",
                         "Belt_ZOUT_OUTLET_L","Belt_ZOUT_OUTLET_R","LB_OUT_MergeBlock",
                         "Belt_PB_BUFFER_SLOT","Franka_1"]
        }
    ),

    # 6) Safety interlocks for robot pick/place
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="safety_rules",
        context="Interlocks",
        content=(
            "Before robot place on Belt_ENTRY_Z1 or PB buffer slot, the conveyor must be stopped (velocity=0). "
            "Before robot pick from Belt_ZOUT_OUTLET_L/R or EB buffer slot, stop that belt as well. "
            "Do not rotate merge/fork switches when related blockage LB is TRUE."
        ),
        meta={
            "intent": "store_safety_interlocks",
            "importance": 0.9, "relevance": 0.85, "transfer": 0.8, "scarcity": 0.85,
            "entities": ["Belt_ENTRY_Z1","Belt_EB_BUFFER_SLOT","Belt_ZOUT_OUTLET_L","Belt_ZOUT_OUTLET_R",
                         "Belt_PB_BUFFER_SLOT","LB_OUT_MergeBlock","Switch_Z2_Fork","Switch_OUT_Merge"]
        }
    ),

    # 7) Executable plan template (ENTRY→FS1→ZOUT→PB buffer)
    MemoryItem(
        msg_role=MsgRole.TASK,
        agent_id="central_agent",
        task_id="MyJoghurt",
        type="plan_template",
        context="Template: ENTRY→FS1→PB_BUFFER via ZOUT",
        content=(
            "Template plan: "
            "[Robot] pick from Belt_EB_BUFFER_SLOT → place on Belt_ENTRY_Z1; "
            "[Belts] start Belt_ENTRY_Z1, Belt_Z1_Z2; "
            "[Routing] read BCS_Z2_Router=FS1 → rotate Switch_Z2_Fork(0); start Belt_Z2_Z3; "
            "rotate Switch_FS1_In(45) if needed; start Belt_Z3_ZF1; "
            "[Station] on LB_FS1_In TRUE → conveyor_to_filling_transition(bottle_id=?, conveyor_id='Belt_Z3_ZF1', stopping_time≈2.0); "
            "[Return] start Belt_ZF1_RET1 → Belt_RET1_ZOUT; set Switch_OUT_Merge(0) for left; start Belt_ZOUT_OUTLET_L; "
            "[Robot] stop Belt_ZOUT_OUTLET_L → pick_bottle_from_conveyor → place_bottle_on_conveyor(Belt_PB_BUFFER_SLOT)."
        ),
        meta={
            "intent": "store_executable_template",
            "importance": 0.92, "relevance": 0.92, "transfer": 0.95, "scarcity": 0.85,
            "entities": ["Belt_EB_BUFFER_SLOT","Belt_ENTRY_Z1","Belt_Z1_Z2","BCS_Z2_Router",
                         "Switch_Z2_Fork","Belt_Z2_Z3","Switch_FS1_In","Belt_Z3_ZF1",
                         "LB_FS1_In","conveyor_to_filling_transition","Belt_ZF1_RET1",
                         "Belt_RET1_ZOUT","Switch_OUT_Merge","Belt_ZOUT_OUTLET_L","Belt_PB_BUFFER_SLOT","Franka_1"]
        }
    ),
]

# ===================================================================
#                             METHOD
# ===================================================================
def build_mock_action_registry():
    return {}

def build_tool_registry():
    # llm = ChatOpenAI(temperature=0)
    # planner_tools = load_tools(["map_path_planner"], llm=llm)
    return {}

def build_agent_profile():
    logger.info("Building agent profile for planner_agent...")

    # Define the agent's basic information and capabilities
    basic_info = BasicInfo(
        name="planner_agent",
        role="order_fulfillment_planner",
        capabilities=[
            "Skill-deep_reasoning",
            "Skill-primitive_reasoning"
        ],
        description="Responsible for generating high level plans for further reasoning node to generate concrete aciton plan based on orders and environmental status."
    )
    logger.debug(f"Basic info set: {basic_info}")

    # Define the agent's psychological traits
    psych_traits = PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.5,
        communication=CommunicationStyle.CONCISE
    )
    logger.debug(f"Psychological traits set: {psych_traits}")

    # Construct and return the full agent profile
    profile = Profile(
        basic=basic_info,
        psych=psych_traits
    )

    logger.info("Agent profile successfully built.")
    return profile

def create_experimental_agent():
    profile = build_agent_profile()
    action_registry = build_mock_action_registry()
    tool_registry = build_tool_registry()

    action_sys = ActionSystem(
        action_registry=action_registry,
        toolkit=tool_registry,
    )

    agent = GeneralAgent(
        profile=profile,
        environment_layout=ENVIRONMENT_LAYOUT,
        launch_gui=False,
        output_mode="plan",
        action_sys=action_sys,
        human = True,
        scenario="My_Joghurt",
        llm_temperature=0.7,
    )
    return agent

task_input = {
    "input": "The current order requires that the bottle be delivered from Z1 to the red switch Z3"
}

# ===================================================================
#                             MAIN
# ===================================================================
async def main():
    # Initialize the experimental agent

    agent = create_experimental_agent()
    agent.memory.learning.add(
        text=BACKGROUND,
        scenario_name="My_Joghurt"
    )
    # for item in SEMANTIC_ITEMS:
    #     agent.memory.add_to_semantic(
    #         item = item,
    #         use_qdrant=True
    #     )

    # result = agent.memory.query_scenario_learning(
    #     hint="""
    #         Task: Move bottle from ENTRY through switch to Filling Station 1, then return to OUTLET.
    #
    #         You are a retrieval-first assistant. Do NOT invent facts.
    #         First retrieve from the knowledge base (triples & prior runs) about the scenario "MyJoghurt" for the task.
    #         Only use retrieved evidence to answer.
    #
    #         ## TASK
    #         Given a natural-language task, return ALL necessary information for planning & execution:
    #         - zones, conveyors (belt ids), switches (ids + allowed angles), sensors (ids), and valid actions with parameters.
    #         - only those entities that are required for THIS task & route.
    #
    #         ## CONSTRAINTS
    #         - Use ONLY ids, properties, and rules present in the retrieved triples/environment layout.
    #         - Action names MUST match the action registry exactly:
    #           ["control_conveyor","set_switch_angle","rotate_switch_to_angle",
    #            "read_barcode","query_lightbarrier",
    #            "conveyor_to_filling_transition","pick_and_place",
    #            "pick_bottle_from_conveyor","place_bottle_on_conveyor","path_planner"].
    #         - `conveyor_to_filling_transition` is valid ONLY for belts directly connected to a filling station.
    #           If not present in evidence, omit it.
    #
    #         ## BEHAVIOR
    #         1) If any required field is missing from retrieval, fill `missing` and DO NOT hallucinate.
    #         2) Only include entities & actions that appear in the evidence for this scenario.
    #         3) Keep velocities within defaults from evidence when present; otherwise 0.45–0.60.
    #         """
    # )
    # print(result)

# ===================================================================
#                             MAIN
# ===================================================================
if __name__ == "__main__":
    asyncio.run(main())