"""
@File: test_OpenHermes_mistral$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import re
import json

# ========== Third-Party Packages ==========
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# ========================
# 💻 Path setup
# ========================
current_dir = os.path.dirname(os.path.abspath(__file__))        # utils/
project_root = os.path.abspath(os.path.join(current_dir, "..")) # ma-sagk-mas/
model_path = os.path.join(project_root, "models", "openhermes-mistral").replace("\\", "/")

# ========================
# ⚙️ Quantization meta_strategy
# ========================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# ========================
# 🧩 Load tokenizer and model
# ========================
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    use_fast=False,
    trust_remote_code=True,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=bnb_config,
    local_files_only=True
)

print("✅ Model successfully loaded to GPU!")

# ========================
# 💬 Prompt setup
# ========================
prompt = (
    "The following text needs to be analyzed:\n"
    "\"Critical error encountered during calibration sequence, immediate stop required.\"\n"
    "Based on the content, assign values to the following fields as in the example below. "
    "Strictly output the result in the following JSON format:\n"
    "{\n"
    '  "redundancy": ,\n'
    '  "scarcity": ,\n'
    '  "transfer": ,\n'
    '  "importance": ,\n'
    '  "relevance": ,\n'
    '  "entities": ["error", "calibration"],\n'
    '  "intent": ""\n'
    "}\n\n"
)

# ========================
# ⚡ Inference
# ========================
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(
    **inputs,
    max_new_tokens=300,
    do_sample=False,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.eos_token_id
)

decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("🟢 Generated result:\n", decoded)

# ========================
# 🧾 Extract JSON block
# ========================
def extract_json(text):
    matches = re.findall(r"\{[\s\S]*?\}", text)
    for match in reversed(matches):
        try:
            json.loads(match)
            return match
        except:
            continue
    return None

raw_output = decoded
json_str = extract_json(raw_output)

if json_str:
    print("🟢 Extracted JSON block:")
    print(json_str)
    try:
        json_data = json.loads(json_str)
        print("✅ Successfully parsed JSON!", json_data)
    except Exception as e:
        print("⚠️ Failed to parse JSON:", e)
else:
    print("⚠️ No JSON block found!")