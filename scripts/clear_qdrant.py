"""
@File: clear_qdrant$.py
@Author: 10045
@Date: 2025/8/3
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
from config import ENV

# ===================================================================
#                             MAIN
# ===================================================================
from qdrant_client import QdrantClient
client = QdrantClient("http://localhost:6333")

all_collections = [
    col.name                         # CollectionDescription → name
    for col in client.get_collections().collections
]

for name in all_collections:
    print(f"Deleting {name} …")
    client.delete_collection(name)

print("✅ 所有 collections 已清空！")

client.delete_collection("my_collection")