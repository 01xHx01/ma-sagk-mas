import logging
from typing import Dict, Any, List
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import upsert_vectors
from neo4j_graphrag.types import EntityType
from config import ENV

logger = logging.getLogger(__name__)

class Neo4jStore:
    """A store that manages Neo4j nodes with vector embeddings."""

    def __init__(
        self,
        label: str,
        index_name: str,
        embedding_model_name: str = "text-embedding-3-large"
    ):
        """Initializes the Neo4jStore.

        Args:
            label: The label of the nodes to create in Neo4j.
            index_name: The name of the vector index to use.
            embedding_model_name: The name of the embedding model to use. Defaults to "text-embedding-3-large".
        """
        self.label = label
        self.index_name = index_name
        self.embedder = OpenAIEmbeddings(model=embedding_model_name)
        self.driver = GraphDatabase.driver(
            ENV["NEO4J_URI"],
            auth=(ENV["NEO4J_USERNAME"], ENV["NEO4J_PASSWORD"])
        )
        self._ensure_vector_index()

    def _ensure_vector_index(self, similarity_function: str = "cosine") -> None:
        """Ensures that the Neo4j vector index exists; creates it if not.

        Args:
            similarity_function: The similarity function used for the vector index. Defaults to "cosine".
        """
        embedding_dim = len(self.embedder.embed_query("probe"))

        with self.driver.session() as session:
            index_exists = session.run(
                """
                SHOW INDEXES YIELD name, type
                WHERE name = $index_name AND type = 'VECTOR'
                RETURN name
                """,
                {"index_name": self.index_name}
            ).single()

            if index_exists:
                logger.info(f"Vector index '{self.index_name}' already exists.")
                return

            create_query = f"""
                CREATE VECTOR INDEX {self.index_name}
                FOR (n:{self.label})
                ON (n.embedding)
                OPTIONS {{
                    indexConfig: {{
                        `vector.dimensions`: {embedding_dim},
                        `vector.similarity_function`: '{similarity_function}'
                    }}
                }}
            """
            session.run(create_query)
            logger.info(f"Created vector index '{self.index_name}' for label '{self.label}'.")

    @staticmethod
    def _sanitize_properties(props: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitizes node properties by removing None and converting dicts/lists to string.

        Args:
            props: A dictionary of raw properties.

        Returns:
            A dictionary with sanitized properties.
        """
        sanitized = {}
        for key, value in props.items():
            if value is None:
                continue
            if isinstance(value, dict):
                sanitized[key] = str(value)
            elif isinstance(value, list):
                sanitized[key] = [str(item) for item in value]
            else:
                sanitized[key] = value
        return sanitized

    def add_node_with_embedding(self, properties: Dict[str, Any], label: str = None) -> str:
        """Creates or merges a Neo4j node with the given properties and adds a vector embedding.

        Args:
            properties: A dictionary of node properties.
            label: Optional custom label for the node.

        Returns:
            The element ID of the created or matched node. Returns an empty string if creation fails.
        """
        sanitized_props = self._sanitize_properties(properties)
        if not sanitized_props:
            logger.warning("No valid properties provided for node creation.")
            return ""

        node_label = label if label else self.label
        node_id = self._create_node(sanitized_props, node_label)
        if not node_id:
            logger.error("Failed to create node.")
            return ""

        embedding_text = (
                sanitized_props.get("description")
                or sanitized_props.get("goal")
                or sanitized_props.get("name")
                or ""
        )
        embedding_vector = self.embedder.embed_query(embedding_text)

        self.upsert_vector(node_id, embedding_vector)
        logger.info(f"Node created with ID: {node_id}, embedding upserted.")

        return node_id

    def _create_node(self, props: Dict[str, Any], label: str) -> str:
        """Creates or merges a node in Neo4j with the given properties to prevent duplicates.

        Args:
            props: A dictionary of sanitized properties.
            label: Node label to use.

        Returns:
            The element ID of the created or matched node. Returns an empty string if creation fails.
        """
        cypher = f"""
            MERGE (n:{label} {{name: $props.name}})
            SET n += $props
            RETURN elementId(n) AS id
        """

        def execute_tx(tx, props):
            result = tx.run(cypher, props=props)
            record = result.single()
            return record["id"] if record else ""

        with self.driver.session() as session:
            node_id = session.execute_write(execute_tx, props)
            if node_id:
                logger.info(f"Successfully merged node with ID: {node_id}")
            else:
                logger.error(f"Cypher MERGE node returned no ID. Props: {props}")
            return node_id

    def add_relation(self, from_id: str, to_id: str, relation_type: str) -> None:
        """Adds a relationship between two nodes.

        Args:
            from_id: The element ID of the start node.
            to_id: The element ID of the end node.
            relation_type: The type of relationship to create.
        """
        cypher = f"""
            MATCH (a), (b)
            WHERE elementId(a) = $from_id AND elementId(b) = $to_id
            MERGE (a)-[r:{relation_type}]->(b)
        """

        with self.driver.session() as session:
            session.run(cypher, from_id=from_id, to_id=to_id)
            logger.info(f"Created relation '{relation_type}' between {from_id} and {to_id}.")

    def upsert_vector(
        self,
        node_id: str,
        embedding: List[float],
        embedding_property: str = "embedding"
    ) -> None:
        """Upserts a vector embedding for a node.

        Args:
            node_id: The element ID of the node.
            embedding: The vector embedding to upsert.
            embedding_property: The property name for the embedding in Neo4j. Defaults to "embedding".
        """
        upsert_vectors(
            self.driver,
            ids=[node_id],
            embeddings=[embedding],
            embedding_property=embedding_property,
            entity_type=EntityType.NODE
        )
        logger.info(f"Upserted embedding vector for node ID: {node_id}.")

    def close(self) -> None:
        """Closes the Neo4j driver connection."""
        self.driver.close()
        logger.info(f"Closed Neo4j driver for label '{self.label}'.")


def test_neo4j_store():
    """Tests Neo4jStore by creating procedure and step nodes, linking them, and running a vector search."""
    store = Neo4jStore(label="ProcedureNode", index_name="ProcedureMemoryIndex")

    procedure_props = {
        "name": "Assemble Part A",
        "goal": "Assemble part A onto the base",
        "version": "v1.0",
        "tags": "assembly",
        "description": "This procedure installs part A precisely onto the base, ensuring alignment and torque standards.",
        "context": "assembly_line",
    }

    logger.info("Creating procedure node and embedding...")
    procedure_id = store.add_node_with_embedding(procedure_props)

    step_props = {
        "name": "Grab Part Step",
        "description": "Use the robot arm to grab part A.",
        "tool": "gripper",
        "args": "{'force': 5}",
        "context": "assembly_line",
    }

    logger.info("Creating step node and embedding...")
    step_id = store.add_node_with_embedding(step_props)

    if procedure_id and step_id:
        logger.info("Linking procedure to step...")
        store.add_relation(procedure_id, step_id, "HAS_STEP")

    query_text = "How to grab the part"
    query_embedding = store.embedder.embed_query(query_text)

    with store.driver.session() as session:
        result = session.run(
            """
            CALL db.index.vector.queryNodes($index_name, 3, $embedding)
            YIELD node, score
            RETURN node.name AS name, node.description AS description, score
            """,
            {
                "index_name": store.index_name,
                "embedding": query_embedding,
            }
        )
        logger.info("Vector search results:")
        for record in result:
            print(f"Name: {record['name']}, Description: {record['description']}, Score: {record['score']:.4f}")

    store.close()
    logger.info("Test completed. Neo4j connection closed.")


if __name__ == "__main__":
    test_neo4j_store()
