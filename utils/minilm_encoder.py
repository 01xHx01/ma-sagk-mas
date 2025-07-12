"""
@File: minilm_encoder$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Third-Party Packages ==========
from transformers import AutoTokenizer, AutoModel
import torch

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModel.from_pretrained(MODEL_PATH)

# ===================================================================
#                             METHOD: encode_text
# ===================================================================
def encode_text(text: str) -> torch.Tensor:
    """
    Encode a text using MiniLM and return mean pooled vector.
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings
