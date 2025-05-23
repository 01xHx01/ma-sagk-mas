from utils.neo4j_client import Neo4jClient

def test_rag_query():
    print("🔎 Initialize Neo4jClient...")
    client = Neo4jClient(index_name="idx_entity_embedding")

    try:
        question = "Which parts does a robot have?"
        print(f"🤖 Question: {question}")
        answer = client.rag_query(question)
        print(f"💡 Answer: {answer}")
    except Exception as e:
        print(f"❌ An error occurred: {e}")
    finally:
        client.close()
        print("✅ Neo4j connection closed.")

if __name__ == "__main__":
    test_rag_query()
