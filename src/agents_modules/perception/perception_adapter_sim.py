"""
@File: perception_adapter_sim$.py
@Author: 10045
@Date: 2025/7/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import List, Tuple, Dict

# ========== Third-Party Packages ==========
from omni.isaac.core.utils.rotations import quat_to_euler_angles

# ========== Internal Application Modules ==========

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ===================================================================
#                             METHOD
# ===================================================================

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class PerceptionAdapter:
    def __init__(self, world):
        self.world = world
        self.scene = world.scene

    def get_franka_state(self) -> Dict:
        robot = self.scene.get_object("panda_robot")
        if not robot:
            return {}
        return {
            "joint_positions": robot.get_joint_positions(),
            "joint_velocities": robot.get_joint_velocities(),
            "gripper_open": all(x > 0.03 for x in robot.get_joint_positions()[-2:]),
        }

    def get_bottle_states(self) -> Dict[str, Tuple[float, float, float]]:
        bottles = {}
        for obj_name, obj in self.scene.object_registry.items():
            if "bottle" in obj_name:
                pos = obj.get_world_pose()[0]
                bottles[obj_name] = tuple(pos)
        return bottles

    def get_switch_angles(self) -> Dict[str, float]:
        switch_states = {}
        for obj_name, obj in self.scene.object_registry.items():
            if "switch" in obj_name:
                rot_quat = obj.get_world_pose()[1]
                angle = quat_to_euler_angles(rot_quat, degrees=True)[2]
                switch_states[obj_name] = angle
        return switch_states

    def get_stopper_positions(self) -> Dict[str, float]:
        stopper_states = {}
        for obj_name, obj in self.scene.object_registry.items():
            if "stopper" in obj_name:
                pos = obj.get_world_pose()[0]
                stopper_states[obj_name] = pos[2]
        return stopper_states

    def get_conveyor_velocities(self) -> Dict[str, Tuple[float, float, float]]:
        conveyor_states = {}
        for obj_name, obj in self.scene.object_registry.items():
            if "conveyor" in obj_name:
                vel = obj.get_linear_velocity()
                conveyor_states[obj_name] = tuple(vel)
        return conveyor_states

    def get_state_snapshot(self) -> Dict:
        return {
            "franka": self.get_franka_state(),
            "bottles": self.get_bottle_states(),
            "switches": self.get_switch_angles(),
            "stoppers": self.get_stopper_positions(),
            "conveyors": self.get_conveyor_velocities()
        }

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
