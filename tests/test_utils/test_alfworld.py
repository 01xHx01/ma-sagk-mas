"""
@File: test_alfworld$.py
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

# ========== Third-Party Packages ==========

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
import os
import sys
import yaml
from alfworld.agents.environment import get_environment
import alfworld

print("✅ Python executable:", sys.executable)
print("✅ alfworld path:", alfworld.__file__)

CONFIG_PATH = os.path.expanduser("~/alfworld_project/alfworld/configs/base_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

env_type = config["env"]["type"]  # "AlfredTWEnv" 或 "AlfredThorEnv"
print("🧪 Using env type:", env_type)

env = get_environment(env_type)(config, train_eval="train")
env = env.init_env(batch_size=1)

obs, info = env.reset()
print("Initial observation:", obs)

for i in range(5):
    cmds = info["admissible_commands"][0]
    if not cmds:
        print("No action, end")
        break
    action = cmds[0]
    obs, reward, done, info = env.step([action])
    print(f"Step {i+1}: Execute action {action}, observation: {obs[0]}")
    if done[0]:
        print("✅ Episode done")
        break