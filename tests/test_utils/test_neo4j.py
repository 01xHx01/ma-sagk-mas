"""
@File: test_neo4j$.py
@Author: 10045
@Date: 2025/7/8
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS & TYPES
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
# ==============================================================
#  Imports
# ==============================================================

from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.indexes import create_vector_index, upsert_vectors
from neo4j_graphrag.types import EntityType
from config import ENV

# ==============================================================
#  Neo4j & Embedding 配置
# ==============================================================

NEO4J_URI      = ENV["NEO4J_URI"]
NEO4J_USER     = ENV["NEO4J_USERNAME"]
NEO4J_PASSWORD = ENV["NEO4J_PASSWORD"]

INDEX_NAME          = "debug_mem_idx"
EMBEDDING_PROPERTY  = "embedding"          # 节点属性名
LABEL               = "TempNode"           # 临时测试节点标签
TEST_TEXT           = "test content"
EMBED_MODEL         = "text-embedding-3-small"

# ==============================================================
#  初始化 Neo4j Driver & Embedder
# ==============================================================

driver   = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
embedder = OpenAIEmbeddings(model=EMBED_MODEL)
dim      = len(embedder.embed_query("probe"))

# ==============================================================
#  ① 创建向量索引（若已存在会抛错，可在测试前手动删除或换名）
# ==============================================================

create_vector_index(
    driver,
    name             = INDEX_NAME,
    label            = LABEL,
    embedding_property = EMBEDDING_PROPERTY,
    dimensions       = dim,
    similarity_fn    = "cosine",
)

# ==============================================================
#  ② 创建测试节点并写入向量
# ==============================================================

vector = embedder.embed_query(TEST_TEXT)

with driver.session() as session:
    rec = session.run(
        f"CREATE (n:{LABEL} {{text: $txt}}) RETURN elementId(n) AS id",
        txt=TEST_TEXT
    ).single()

    upsert_vectors(
        driver,
        ids               = [rec["id"]],
        embedding_property = EMBEDDING_PROPERTY,
        embeddings        = [vector],
        entity_type       = EntityType.NODE,   # 默认就是 NODE，写明便于阅读
    )

# ==============================================================
#  ③ 直接用 Cypher 做 KNN 验证
# ==============================================================

with driver.session() as session:
    result = session.run(
        """
        CALL db.index.vector.queryNodes($index, 3, $vec)
        YIELD node, score
        RETURN node.text AS text, score
        """,
        index = INDEX_NAME,
        vec   = vector,
    ).data()
    print("Cypher KNN 结果:", result)

# ==============================================================
#  ④ 使用 VectorRetriever 验证
# ==============================================================

retriever = VectorRetriever(
    driver,
    INDEX_NAME,
    embedder,
    return_properties=["text"]  # TempNode 目前只有 text 属性
)

hits = retriever.search(query_text=TEST_TEXT, top_k=3)
print([item.content for item in hits.items])

# ==============================================================
#  ⑤ 关闭驱动
# ==============================================================

driver.close()