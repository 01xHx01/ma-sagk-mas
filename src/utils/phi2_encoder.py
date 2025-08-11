"""
@File: phi2_encoder$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
import os
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

logger = logging.getLogger(__name__)
current_dir   = os.path.dirname(os.path.abspath(__file__))      # utils/
project_root  = os.path.abspath(os.path.join(current_dir, ".."))  # ma-sagk-mas/
local_model_path = os.path.join(project_root, "models", "phi-2").replace("\\", "/")
print("✅ local_model_path =", local_model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("[Phi-2] device:", device)

tokenizer = AutoTokenizer.from_pretrained(
    local_model_path,
    local_files_only=True,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    local_files_only=True,
    trust_remote_code=True,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

def call_phi2(prompt: str, max_tokens: int = 300) -> str:
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
            temperature=0.1,
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        first_brace = decoded.find("{")
        last_brace = decoded.find("}", first_brace)
        json_str = decoded[first_brace:last_brace+1] if first_brace != -1 and last_brace != -1 else decoded
        return json_str
    except Exception as e:
        print(f"[Phi-2 Encoder] ⚠️ Reasoning Failure: {e}")
        return "{}"
