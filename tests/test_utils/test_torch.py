"""
@File: test_torch$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Third-Party Packages ==========
import torch, os, platform

# ===================================================================
#                             MAIN
# ===================================================================
print("torch:", torch.version)
print("cuda available:", torch.cuda.is_available())
print("built w/ cuda:", torch.version.cuda)
print("device count:", torch.cuda.device_count())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")