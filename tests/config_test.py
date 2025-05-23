from config import get_settings  # 导入你写的代码

_cfg = get_settings()
print(f"openAI_key: {_cfg.openai_api_key}")
print(f"neo4j_username: {_cfg.neo4j_username}")
print(f"neo4j_password: {_cfg.neo4j_password}")
print(f"neo4j_uri: {_cfg.neo4j_uri}")

