from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
import os, itertools, json
from config import get_settings

_cfg = get_settings()

EMBED_MODEL = "text-embedding-3-small" # 1536 dimension, consistent with the example index
BATCH_SIZE = 100

driver = GraphDatabase.driver(_cfg.neo4j_uri,
                              auth=(_cfg.neo4j_username, _cfg.neo4j_password))
embedder = OpenAIEmbeddings(
    model = EMBED_MODEL,
    api_key=_cfg.openai_api_key
)

with driver.session() as sess:
# 1) Remove all text that needs to be embedded
    recs = sess.run("""
        MATCH (n) WHERE n.embedding IS NULL         // Avoid duplicate generation
        WITH n, coalesce(n.name) AS text
        RETURN id(n) AS id, text
    """).data()

# 2) Generate and write back in batches
    for chunk in (recs[i:i+BATCH_SIZE] for i in range(0,len(recs),BATCH_SIZE)):
        texts = [r["text"] for r in chunk]
        resp  = embedder.client.embeddings.create(
                    input=texts, model=EMBED_MODEL)
        vecs = [d.embedding for d in resp.data]
        for r, v in zip(chunk, vecs):
            sess.run("""
                MATCH (n) WHERE id(n) = $id
                SET   n.embedding = $emb
            """, id=r["id"], emb=v)

driver.close()
print("✅ All embeds and writes are completed")
