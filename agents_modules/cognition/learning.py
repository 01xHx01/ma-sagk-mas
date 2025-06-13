"""
* Multi-Tier learning module – Reflexion-style.
* Compatible with memory_base.MemoryModule unified event schema.
* Uses the `instructor` package to force the LLM to emit structured JSON
* for low / mid / high-level reflections.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from dataclasses import dataclass, asdict
from dotenv import load_dotenv
from typing import Dict, Any, List, Optional, Callable
from instructor import patch
from pydantic import BaseModel, Field, ValidationError
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# ---- Internal Dependencies ----
from agents_modules.memory_base import MemoryModule
from agents_modules.cognition_utils.reflection_pool import (ReflectionPool,
                                                            SemanticRetriever)

# ===================================================================
# MultiTierLearning
# ===================================================================

# ========== Reflection Data Structure ==========
@dataclass
class Reflection:
    """
    Unified reflection object:
        level: low | mid | high
        task_type: e.g. "web_search" / "math"
        fail_root: root cause string
        suggestion: natural-language fix tip
    """   
    goal: str
    level: str          # low | mid | high
    task_type: str
    fail_root: str
    suggestion: str

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

# ========== Instructor Schema ==========
class ReflSchema(BaseModel):
    goal: str = Field(description="Task description or objective")
    level: str = Field(description="low / mid / high")
    task_type: str
    fail_root: str
    suggestion: str
    
# ========== Learning main class ==========    
class MultiTierLearning:
    """
    * immediate   – observation caching / few-shot
    * short_term  – ReAct + Reflexion with hierarchical reflections
    * long_term   – episodic → semantic derivation (summaries/KG)
    """
    def __init__(self, 
                 memory: MemoryModule, 
                 reflections: ReflectionPool,
                 retriever: SemanticRetriever,
                 filter_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
                 ):
        self.memory = memory
        self.reflections = reflections
        self.retriever = retriever
        self.filter_fn = filter_fn
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # ------------------------------------------------------------------ #
    #                       Helper                        
    # ------------------------------------------------------------------ #

    # ---- build unified event ----    
    @staticmethod
    def _make_event(
        event_type: str,
        payload: Dict[str, Any],
        agent,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return a dict that follows the unified event schema."""
        return {
            "type": event_type,
            "timestamp": datetime.now().isoformat(),
            "agent_id": getattr(agent, "agent_id", "agent-1"),
            "meta": meta or {},
            "payload": payload,
        }

    # ---- Reflexion Generation via Instructor ----
    @staticmethod
    def _generate_layered_reflection(self, 
                                     agent, 
                                     action: Dict[str, Any], 
                                     result: Dict[str, Any]
                                     ) -> List[Reflection]:
        """
        * Produce low / mid / high level reflections based on a failure.
        * Returns a list of Reflection dataclass instances.
        * Ask the LLM to return 3 reflection objects in JSON, validated
        by instructor+pydantic.  
        * Fallback to static template if LLM output is invalid.        
        """
        fail_reason = result.get("error", "unknown failure")
        task_type   = str(action.get("type", "generic"))
        strategy    = getattr(agent, "current_strategy", "unknown")
        goal = agent.mental_state.get("goal", {}).get("desc", "unknown goal")
        
        typed_llm = patch(agent.llm)
        
        # Instructor Prompt
        system_prompt = (
            "You are Reflexion module for an autonomous agent.  "
            "Given a failed action, produce THREE reflections:\n"
            "  * low  – action-level fix\n"
            "  * mid  – task-strategy adjustment\n"
            "  * high – meta-strategy suggestion\n\n"
            "Return ONLY a JSON array of 3 objects following the schema."
        )

        user_prompt = (
            f"Action: {action}\n"
            f"Failure: {fail_reason}\n"
            f"Goal: {goal}\n"
            f"Current reasoning strategy: {strategy}\n"
            "Generate the reflections now."
        )

        try:
            models: List[ReflSchema] = typed_llm(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_model=List[ReflSchema],
                max_retries=2,
            )
            return [
                Reflection(
                    goal=m.goal,
                    level=m.level,
                    task_type=m.task_type,
                    fail_root=m.fail_root,
                    suggestion=m.suggestion,        
                )
                for m in models
            ]
        except (ValidationError, Exception):
            # fallback
            return [
                Reflection(
                    goal = goal,
                    level="low",
                    task_type=task_type,
                    fail_root=fail_reason,
                    suggestion=f"Ensure `{action}` is valid in current environment.",    
                ),
                Reflection(
                    goal = goal,
                    level="mid",
                    task_type=task_type,
                    fail_root=fail_reason,
                    suggestion=(
                        f"Strategy `{strategy}` may not suit `{task_type}`. "
                        "Switching strategy."
                    ),   
                ),
                Reflection(
                    goal = goal,
                    level="high",
                    task_type=task_type,
                    fail_root=fail_reason,
                    suggestion=(
                        "Repeated failure indicates meta-policy bias; decrease "
                        f"weight of `{strategy}` or retrain planner."
                    ),
                ),
            ]       

    # ---- Strategy Adapt ----
    @staticmethod
    def _adapt_strategy_from_reflection(self, agent, refl: Reflection):
        """
        Based on reflection content, adjust 
        * prompt, 
        * reasoner, 
        * meta-policy.
        """
        level = refl.level.lower()
        suggestion = refl.suggestion.lower()

        if level == "low":
            if hasattr(agent.reasoner, "injected_reflections"):
                agent.reasoner.injected_reflections.append(f"[Low-level Tip] {refl.suggestion}")
        elif level == "mid":
            strategy_map = agent.cognition.reasoner_map
            for key in strategy_map:
                if key in suggestion:
                    agent.current_strategy = key
                    try:
                        agent.reasoner = strategy_map[key]()
                    except Exception as e:
                        print(f"[Warning] Failed to instantiate reasoner '{key}': {e}")
                    break
        elif level == "high":
            meta_ctrl = getattr(agent, "meta_strategy", None)
            if meta_ctrl:
                meta_ctrl.penalize(agent.current_strategy, weight=0.1)
                meta_ctrl.reinforce("verify", weight=0.05)  
        
    # ------------------------------------------------------------------ #
    #                       Immediate Learning                       
    # ------------------------------------------------------------------ #
    def immediate(self, agent, obs: str):
        """
        Can be used for few-shot prompt creation/recent case retrieval initialization.
        """
        if hasattr(agent.reasoner, "recent_examples"):
            agent.reasoner.recent_examples.append(obs)

        evt = self._make_event(
            "observation",
            payload={"content": obs},
            agent=agent,
            meta={"phase": "immediate"},
        )
        self.memory.write_event(evt)
        
    # ------------------------------------------------------------------ #
    #                       Short-Term Learning                       
    # ------------------------------------------------------------------ #
    def short_term(self, 
                   agent, 
                   thought: str, 
                   action: Dict[str, Any], 
                   result: Dict[str, Any]
                   ):
        """
        The reflection mechanism is triggered when writing to STM+ fails.
        """
        # Writing inference records
        event = self._make_event("thought",
                                 payload={"thought": thought, "action": action, "result": result},
                                 agent=agent,
                                 meta={
                                       "goal": agent.mental_state.get("goal", {}),
                                       "strategy": getattr(agent, "current_strategy", "unknown"),
                                      },
                                 )
        
        self.memory.write_event(event)
        
        # Successful experience store
        if "error" not in result:
            agent.mental_state["rew"]["last"] = result.get("reward", 1)
            agent.mental_state["emo"]["state"] = "engaged"
            
            self.memory.write_event(
                self._make_event(
                    "success_case",
                    payload={"summary": f"{thought} ⇒ {result}"},
                    agent=agent,
                )
            )
            return        

        # Check for errors, add reflections (reflections should clearly state what was reflected on/what failed/what was attempted to fix)
        agent.mental_state["emo"]["state"] = "frustrated"
        agent.mental_state["wm"]["last_error"] = result.get("error")
        agent.mental_state["rew"]["last"] = result.get("reward", -1)

        for refl in self._generate_layered_reflection(agent, action, result):
            json_ref = refl.to_json()
            if self.filter_fn and not self.filter_fn(json_ref):
                continue

            # memory
            self.memory.write_event(
                self._make_event("reflection", payload=json_ref, agent=agent)
            )

            # shared pool
            self.reflections.add(
                level=refl.level,
                content=refl.suggestion,
                meta={
                    "goal": refl.goal,
                    "task_type": refl.task_type,
                    "fail_root": refl.fail_root,
                    "agent_id": getattr(agent, "agent_id", "agent-1"),
                    "timestamp": datetime.now().isoformat(),
                },
            )

            # semantic retriever
            self.retriever.add(text=refl.suggestion, payload=json_ref)

            # inject into reasoner
            if hasattr(agent.reasoner, "injected_reflections"):
                agent.reasoner.injected_reflections.append(
                    f"[{refl.level}] {refl.suggestion}"
                )
            
    # ------------------------------------------------------------------ #
    #                       Long-Term Learning                       
    # ------------------------------------------------------------------ #
    def long_term(self, agent):
        """
        Perform derivation after every N events: extract knowledge from the episodic (e.g., behavior patterns, summaries, triples)
        """
        episodic_items = [itm for itm in self.memory.ltm if itm.mtype == "episodic"]

        if len(episodic_items) and len(episodic_items) % 50 == 0:
            summary = self._derive_semantic_summary(episodic_items)
            self.memory.write_event(
                self._make_event(
                    "summary",
                    payload={"text": summary},
                    agent=agent,
                    meta={"note": "auto-derived every 50 events"},
                )
            )

    # --- Internal Helper ---
    @staticmethod
    def _upsert_graph(triples: Dict[str, Any]):
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as sess:
            # Upsert nodes using APOC
            for n in triples["nodes"]:
                sess.run(
                    """
                    CALL apoc.merge.node([$label], {id: $id}, $props, $props)
                    """,
                    label=n["label"],
                    id=n["id"],
                    props=n["props"]
                )

            # Upsert edges using parameterized Cypher
            for src, rel, dst in triples["edges"]:
                sess.run(
                    """
                    MATCH (a {id: $src}), (b {id: $dst})
                    CALL apoc.merge.relationship(a, $rel_type, {}, {}, b)
                    YIELD rel
                    RETURN rel
                    """,
                    src=src,
                    dst=dst,
                    rel_type=rel
                )
        driver.close()

    def _parse_reflection(self, rjson: Dict[str, Any]) -> Dict[str, Any]:
        rid = f"refl_{hash(rjson['suggestion']) & 0xfffffff}"
        emb = self.embedder.encode(rjson["suggestion"]).tolist()

        nodes = [
            {"id": rid,
             "label": "Reflection",
             "props": {"text": rjson["suggestion"],
                       "level": rjson["level"],
                       "embedding": emb}},
            {"id": f"goal_{hash(rjson['goal']) & 0xffff}",
             "label": "Goal",
             "props": {"name": rjson["goal"]}},
            {"id": f"task_{hash(rjson['task_type']) & 0xffff}",
             "label": "TaskType",
             "props": {"name": rjson["task_type"]}},
            {"id": f"fail_{hash(rjson['fail_root']) & 0xffff}",
             "label": "FailRoot",
             "props": {"reason": rjson["fail_root"]}},
        ]
        edges = [
            (rid, "HAS_GOAL", nodes[1]["id"]),
            (rid, "TASK_TYPE", nodes[2]["id"]),
            (rid, "FAIL_CAUSE", nodes[3]["id"]),
        ]
        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def _derive_semantic_summary(episodes: list) -> str:
        """
        Temporarily use text aggregation method, and KG Builder / DSL template generation can be connected in the future
        """
        lines = []
        for item in episodes[-10:]:
            try:
                event = json.loads(item.content)
                payload = event.get("payload", {})
                thought = payload.get("thought", "")
                result = payload.get("result", {})
                lines.append(f"Thought: {thought} => Result: {result}")
            except Exception:
                lines.append(f"[Unparsed memory item] {item.content}")
        return "\n".join(lines) or "No significant semantic info."

# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ---- 