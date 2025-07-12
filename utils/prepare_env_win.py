"""
@File: prepare_env_win$.py
@Author: 10045
@Date: 2025/7/10
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import requests

# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer

# ========== Internal Application Modules ==========
from config import BASE_DIR

# ===================================================================
#                             MAIN
# ===================================================================
def delete_qdrant_collection():
    url = "http://localhost:6333/collections/reflection_pool"
    try:
        resp = requests.delete(url)
        if resp.status_code == 200 or resp.status_code == 202:
            print("✅ Qdrant collection 'reflection_pool' deleted successfully.")
        elif resp.status_code == 404:
            print("ℹ️ Collection 'reflection_pool' not found, no need to delete.")
        else:
            print(f"⚠️ Unexpected response: {resp.status_code} {resp.text}")
    except Exception as e:
        print(f"❌ Failed to connect to Qdrant: {e}")

def download_and_cache_model(model_path):
    os.makedirs(model_path, exist_ok=True)
    print(f"💾 Caching model to: {model_path}")

    os.environ["HF_HOME"] = model_path
    os.environ["TRANSFORMERS_CACHE"] = model_path

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder=model_path)
    print("✅ Model downloaded and cached successfully.")

def verify_model(model_path):
    print("🔎 Verifying local model load...")
    os.environ["HF_HOME"] = model_path
    os.environ["TRANSFORMERS_CACHE"] = model_path

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("✅ Local model loaded without downloading again.")

if __name__ == "__main__":
    model_cache_path = os.path.abspath(str(BASE_DIR/ "models"))

    delete_qdrant_collection()
    #download_and_cache_model(model_cache_path)
    #verify_model(model_cache_path)

    print("\n🎉 Environment prepared successfully! You can now run your agent without online downloads.")