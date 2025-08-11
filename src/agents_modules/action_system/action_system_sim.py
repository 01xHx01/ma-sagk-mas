"""
@File: action_system_sim$.py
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
import socket
from typing import List, Tuple, Dict

# ========== Third-Party Packages ==========
from isaac_core.utils.types import ArticulationAction
from isaac_core.utils.rotations import quat_to_euler_angles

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
class SimActionAdapter:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, env_mode: str = "isaac", enable_socket: bool = False):
        self.env_mode = env_mode
        self.enable_socket = enable_socket
        self.socket_client_1 = None
        self.socket_client_2 = None
        self.world = None
        self.scene = None
        self._assembler = None

        if self.enable_socket:
            self._init_sockets()

    def _init_sockets(self, host: str = "127.0.0.1", port1: int = 8080, port2: int = 8081):
        try:
            self.socket_client_1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket_client_1.connect((host, port1))
            print(f"[Socket] Connected to port {port1}")
        except Exception as e:
            print(f"[Socket ERROR] Failed to connect to port {port1}: {e}")

        try:
            self.socket_client_2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket_client_2.connect((host, port2))
            print(f"[Socket] Connected to port {port2}")
        except Exception as e:
            print(f"[Socket ERROR] Failed to connect to port {port2}: {e}")

    def bind_world(self, world):
        self.world = world
        self.scene = world.scene
        if hasattr(world.scene, 'assembler'):
            self._assembler = world.scene.assembler

    def set_franka_joints(self, joints: List[float]) -> dict:
        if self.enable_socket and self.socket_client_1:
            try:
                msg = str(joints) + "\n"
                self.socket_client_1.send(msg.encode("utf-8"))
                return {"success": True, "method": "socket", "detail": msg}
            except Exception as e:
                return {"success": False, "method": "socket", "error": str(e)}
        else:
            try:
                robot = self.scene.get_object("panda_robot")
                robot.apply_action(ArticulationAction(joint_positions=joints))
                return {"success": True, "method": "api", "joints": joints}
            except Exception as e:
                return {"success": False, "error": str(e)}

    def rotate_switch_to_angle(self, switch_id: int, target_angle: float, tolerance: float = 3.0) -> dict:
        try:
            name = f"switch{switch_id}"
            switch = self.scene.get_object(name)
            if not switch:
                return {"success": False, "error": f"Switch {name} not found"}

            rot_quat = switch.get_world_pose()[1]
            current_angle = quat_to_euler_angles(rot_quat, degrees=True)[2]
            diff = target_angle - current_angle

            if abs(diff) < tolerance:
                return {"success": True, "angle": current_angle, "status": "already aligned"}

            angular_z = diff * 0.1
            switch.set_angular_velocity([0, 0, angular_z])
            return {"success": True, "target": name, "target_angle": target_angle, "set_velocity": angular_z}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def move_bottle_to_switch_hole(self, bottle_id: int, switch_id: int, offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
        try:
            bottle_name = f"bottle{bottle_id}"
            switch_name = f"switch{switch_id}"
            bottle = self.scene.get_object(bottle_name)
            switch = self.scene.get_object(switch_name)
            if not bottle:
                return {"success": False, "error": f"Bottle {bottle_name} not found"}
            if not switch:
                return {"success": False, "error": f"Switch {switch_name} not found"}

            switch_pos = switch.get_world_pose()[0]
            target_pos = [switch_pos[0] + offset[0], switch_pos[1] + offset[1], switch_pos[2] + offset[2]]
            bottle.set_world_pose(position=target_pos)
            return {"success": True, "target": bottle_name, "new_pos": target_pos}
        except Exception as e:
            return {"success": False, "error": str(e)}


    def fix_gripper_to_bottle(self) -> dict:
        try:
            if not self._assembler:
                return {"success": False, "error": "Assembler not available"}

            joint = self._assembler.create_fixed_joint(
                prim_path="/World/joint_fixed",
                target0="/World/franka/factory_franka/panda_fingertip_centered",
                target1="/World/bottle/bottle",
                fixed_joint_offset=[0.0, 0.0, 0.07],
            )
            return {"success": True, "joint_created": True}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def control_conveyor(self, conveyor_id: int, velocity: float) -> dict:
        try:
            name = f"conveyor_{conveyor_id}"
            conveyor = self.scene.get_object(name)
            if conveyor:
                conveyor.set_linear_velocity([velocity, 0, 0])
                return {"success": True, "target": name, "velocity": velocity}
            else:
                return {"success": False, "error": f"Conveyor {name} not found"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def set_switch_angle(self, switch_id: int, angle: float) -> dict:
        try:
            name = f"switch{switch_id}"
            switch = self.scene.get_object(name)
            if not switch:
                return {"success": False, "error": f"Switch {name} not found"}
            switch.set_angular_velocity([0, 0, angle])
            return {"success": True, "target": name, "angular_z": angle}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def move_bottle(self, bottle_id: int, pos: Tuple[float, float, float]) -> dict:
        try:
            name = f"bottle{bottle_id}"
            bottle = self.scene.get_object(name)
            if not bottle:
                return {"success": False, "error": f"Bottle {name} not found"}
            bottle.set_world_pose(position=pos)
            return {"success": True, "target": name, "new_pos": pos}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def toggle_stopper(self, stopper_id: int, engaged: bool, direction: str = "z") -> dict:
        try:
            name = f"stopper{stopper_id}"
            stopper = self.scene.get_object(name)
            if not stopper:
                return {"success": False, "error": f"Stopper {name} not found"}
            pos = stopper.get_world_pose()[0]
            delta = 0.05
            if direction == "z":
                new_pos = [pos[0], pos[1], pos[2] + delta if engaged else pos[2] - delta]
            elif direction == "y":
                new_pos = [pos[0], pos[1] + delta if engaged else pos[1] - delta, pos[2]]
            else:
                return {"success": False, "error": "Invalid direction"}
            stopper.set_world_pose(position=new_pos)
            return {"success": True, "target": name, "engaged": engaged, "axis": direction}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def grasp_bottle(self) -> dict:
        try:
            robot = self.scene.get_object("panda_robot")
            if not robot:
                return {"success": False, "error": "Franka not found"}
            joint_positions = robot.get_joint_positions()
            joint_positions[-2:] = [0.01, 0.01]
            robot.apply_action(ArticulationAction(joint_positions=joint_positions))
            return {"success": True, "action": "grasp"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def release_bottle(self) -> dict:
        try:
            robot = self.scene.get_object("panda_robot")
            if not robot:
                return {"success": False, "error": "Franka not found"}
            joint_positions = robot.get_joint_positions()
            joint_positions[-2:] = [0.04, 0.04]
            robot.apply_action(ArticulationAction(joint_positions=joint_positions))
            return {"success": True, "action": "release"}
        except Exception as e:
            return {"success": False, "error": str(e)}