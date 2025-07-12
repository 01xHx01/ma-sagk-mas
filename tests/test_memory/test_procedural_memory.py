# -*- coding: utf-8 -*-
"""
@File: test_procedural_memory.py
@Author: 10045
@Date: 2025/6/22
@Description: Brief description of this module's purpose.
"""

# ===================================================================
#                             IMPORTS
# ===================================================================
import time
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from src.agents_modules.memory.procedural_memory import ProceduralMemory

# ===================================================================
#                             MAIN
# ===================================================================
def test_advanced_procedural_memory():
    model_name= "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name, device="cuda")
    embedding = HuggingFaceEmbeddings(model_name=model_name)
    embedding._client = model
    proc_mem = ProceduralMemory(embedding)

    # ✅ Clear database (for testing only)
    with proc_mem.graph_store.driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")

    meta1 = {
        "name": "Assemble Part A",
        "goal": "Complete assembly of Part A",
        "version": "v1.0",
        "conditions": {"temperature": "20-25°C"},
        "tags": ["assembly", "line1"],
        "agent_id": "robot_arm_1",
        "task_id": f"assemble_{int(time.time())}",
        "context": "assembly_line"
    }

    steps1 = [
        {"description": "Pick up Part A", "tool": "gripper", "args": {"force": 5}, "dependencies": [], "conditions": {"aligned": True}},
        {"description": "Move to assembly position", "tool": "arm.move_to", "args": {"x": 100, "y": 200}, "dependencies": [], "conditions": {"clear_path": True}},
        {"description": "Install Part A onto base", "tool": "screwdriver", "args": {"torque": 3}, "dependencies": [], "conditions": {"position_verified": True}}
    ]

    print("\n🚀 Adding procedure: Assemble Part A")
    proc_mem.add_procedure(meta1, steps1)

    with proc_mem.graph_store.driver.session() as s:
        res = s.run("MATCH (p:ProcedureNode {name: $name}) RETURN p", name="Assemble Part A")
        node = res.single()
        assert node is not None, "Procedure node not found in Neo4j"
        print("✅ Procedure node exists in Neo4j:", node["p"]["name"])

        res_steps = s.run("""
            MATCH (p:ProcedureNode {name: $name})-[:HAS_STEP]->(s:StepNode)
            RETURN s
        """, name="Assemble Part A")
        steps_list = list(res_steps)
        assert len(steps_list) == 3, f"Incorrect number of steps, expected 3 but got {len(steps_list)}"
        print("✅ Correct number of step nodes in Neo4j:", len(steps_list))

    meta2 = {
        "name": "Lubrication Process",
        "goal": "Lubricate robotic arm joints",
        "version": "v1.0",
        "tags": ["maintenance"],
        "agent_id": "maintenance_bot",
        "task_id": f"lube_{int(time.time())}",
        "context": "maintenance"
    }

    steps2 = [
        {"description": "Clean old grease", "tool": "cleaner", "args": {"pressure": 2}, "dependencies": [], "conditions": {"power_off": True}},
        {"description": "Apply new lubricant", "tool": "lubricator", "args": {"amount": "50ml"}, "dependencies": [], "conditions": {"cleaned": True}}
    ]

    print("\n🚀 Adding procedure: Lubrication Process")
    proc_mem.add_procedure(meta2, steps2)

    meta_evolved = {
        "name": "Assemble Part A v2",
        "goal": "Optimized assembly process for Part A",
        "version": "v2.0",
        "tags": ["assembly", "optimized"],
        "agent_id": "robot_arm_1",
        "task_id": f"assemble_v2_{int(time.time())}",
        "context": "assembly_line"
    }

    steps_evolved = [
        {"description": "Automatically detect Part A position", "tool": "vision_sensor", "args": {}, "dependencies": [], "conditions": {"good_lighting": True}},
        {"description": "Auto pick and install Part A", "tool": "gripper_advanced", "args": {"force": 4}, "dependencies": [], "conditions": {"position_verified": True}}
    ]

    print("\n🔄 Creating evolved procedure: Assemble Part A v2")
    proc_mem.evolve_procedure("Assemble Part A", meta_evolved, steps_evolved)

    with proc_mem.graph_store.driver.session() as s:
        res = s.run("""
            MATCH (new:ProcedureNode {name: $new_name})-[:EVOLVED_FROM]->(old:ProcedureNode {name: $old_name})
            RETURN new, old
        """, new_name="Assemble Part A v2", old_name="Assemble Part A")
        rel = res.single()
        assert rel is not None, "EVOLVED_FROM relationship not established"
        print("✅ EVOLVED_FROM relationship verified")

    with proc_mem.graph_store.driver.session() as s:
        s.run("""
            MATCH (p1:ProcedureNode {name: $p1}), (p2:ProcedureNode {name: $p2})
            MERGE (p1)-[:RECOMMENDS_NEXT]->(p2)
        """, p1="Assemble Part A", p2="Lubrication Process")

    print("\n✨ Recommending next procedures for: Assemble Part A")
    recs = proc_mem.recommend_next_procedures("Assemble Part A", top_k=3)
    assert "Lubrication Process" in recs, "Recommendation does not include Lubrication Process"
    print("✅ Recommendation verified:", recs)

    proc_mem.close()
    print("\n✅ Test completed, resources closed.")


if __name__ == "__main__":
    test_advanced_procedural_memory()

