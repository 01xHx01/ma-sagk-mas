"""
@File: demo_transition_model$.py
@Author: 10045
@Date: 2025/6/24
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Internal Application Modules ==========
from agents_modules.world_model.state_model import (
    StateSchema,
    TaskContext
)
from agents_modules.world_model.transition_model import (
    TransitionModelV3,
    TransitionModelV2
)

# ===================================================================
#                             MAIN
# ===================================================================

# ========== Step 1: Prepare the State ==========
state1 = StateSchema(task_context=TaskContext(role="loader", task_status="idle"))
state2 = StateSchema(task_context=TaskContext(role="loader", task_status="working"))
state3 = StateSchema(task_context=TaskContext(role="loader", task_status="paused"))
state4 = StateSchema(task_context=TaskContext(role="loader", task_status="error"))

# ========== Step 2: Initialize TransitionModelV3 ==========
tm = TransitionModelV3(version="v3.0")

# ========== Step 3: 记录 transition ==========
tm.record_transitions([
    (state1, "start_work", state2, 0.9, 5.0),
    (state2, "pause", state3, 0.8, -1.0),
    (state3, "resume", state2, 0.85, 3.0),
    (state2, "stop", state1, 0.95, 2.0),
    (state2, "error_detected", state4, 0.6, -5.0),
    (state4, "reset", state1, 0.7, 1.0)
])

# ========== Step 4: Query the path ==========
print("\n--- Query Default ---")
paths_default = tm.query_paths_bfs(max_depth=3, mode='default')
for p in paths_default:
    print("Path:")
    for rec in p:
        print(f"  {rec.action}, prob={rec.metadata['probability']}, reward={rec.metadata['reward']}")

print("\n--- Query TopK ---")
paths_topk = tm.query_paths_bfs(max_depth=3, mode='topk', top_k=2)
for p in paths_topk:
    print("Path:")
    for rec in p:
        print(f"  {rec.action}, prob={rec.metadata['probability']}, reward={rec.metadata['reward']}")

print("\n--- Query Sampling ---")
paths_sample = tm.query_paths_bfs(max_depth=3, mode='sampling')
for p in paths_sample:
    print("Sampled Path:")
    for rec in p:
        print(f"  {rec.action}, prob={rec.metadata['probability']}, reward={rec.metadata['reward']}")

# ========== Step 6: Predict ==========
predicted_state = tm.predict(state1, "start_work", mode='greedy')
print("\n--- Predict ---")
print(f"Predicted State from 'idle' + 'start_work' -> {predicted_state.task_context.task_status}")

pairs = [
    (state1, "start_work"),
    (state2, "pause"),
    (state3, "resume"),
    (state2, "error_detected")
]
batch_results = tm.batch_predict(pairs, mode='greedy')
print("\n--- Batch Predict ---")
for idx, pred_state in enumerate(batch_results):
    if pred_state:
        print(f"Batch {idx}: {pred_state.task_context.task_status}")
    else:
        print(f"Batch {idx}: No prediction")

# ========== Step 6: Update probabilities and rewards ==========
tm.update_edge_probability(state2, state3, new_probability=0.75)
tm.update_edge_reward(state2, state3, new_reward=-2.0)

# Check again to see the update effect
print("\n--- Query After Update ---")
paths_updated = tm.query_paths_bfs(max_depth=3, mode='default')
for p in paths_updated:
    print("Path:")
    for rec in p:
        print(f"  {rec.action}, prob={rec.metadata['probability']}, reward={rec.metadata['reward']}")

# ========== Step 7: Save / Load ==========
tm.save()

# Reload
tm2 = TransitionModelV3()
tm2.load()

# ========== Step 7: Visualization ==========
tm2.visualize_graph()