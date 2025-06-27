# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from dotenv import load_dotenv
from typing import Dict, Any, List, Optional, Callable
from pydantic import BaseModel, Field, ValidationError

# ========== Third-Party Packages ==========
from instructor import patch
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from agents_modules.cognition.cognition_base import LearningStrategy
# ========== Internal Application Modules ==========
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.memory.event_record import EventRecord
from agents_modules.cognition.reflection_pool import ReflectionPool, SemanticRetriever

# ===================================================================
#                             Environment & default constants
# ===================================================================
load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
@dataclass
class Reflection:
    goal: str
    level: str  # low | mid | high
    task_type: str
    fail_root: str
    suggestion: str

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

class ReflSchema(BaseModel):
    goal: str = Field(description="Task description or objective")
    level: str = Field(pattern="^(low|mid|high)$")
    task_type: str
    fail_root: str
    suggestion: str

# ===================================================================
#                             CLASS: MultiTierLearning
# ===================================================================
class MultiTierLearning:
    """
    * immediate – observation caching / few-shot
    * short_term – ReAct + Reflexion with hierarchical reflexions
    * long_term – episodic → semantic derivation (summaries/KG)
    """
    def __init__(self, 
                 memory: MemoryModule, 
                 reflections: ReflectionPool,
                 retriever: SemanticRetriever,
                 *,
                 filter_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
                 reflect_every: int = 1,
                 summarise_every: int = 50,
                 ):
        self.memory = memory
        self.reflections = reflections
        self.retriever = retriever
        self.filter_fn = filter_fn
        self.reflect_every = max(reflect_every, 1)
        self.summarise_every = max(summarise_every, 10)

        # ~~~~~~ helpers ~~~~~~
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self._refl_ctr = 0
        self._sum_ctr = 0
        self._typed_llm = None  # lazy init

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    def _typed_model(self):
        if self._typed_llm is None:
            api_key = os.getenv("OPENAI_API_KEY")
            raw = OpenAI(api_key=api_key)
            self._typed_llm = patch(raw)
        return self._typed_llm

    @staticmethod
    def _now_ts() -> float:
        return datetime.now(timezone.utc).timestamp()

    def _make_event(
        self,
        *,
        mtype: str,
        content: str,
        agent,
        context: str = "cognition",
        meta: Optional[Dict[str, Any]] = None,
        tool: Optional[str] = None,
        args: Optional[Dict[str, Any]] = None,
        result: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return dict fully aligned with `EventRecord`."""
        return {
            "task_id": getattr(agent, "task_id", "task_default"),
            "agent_id": getattr(agent, "agent_id", "agent_default"),
            "type": mtype,
            "content": content,
            "context": context,
            "tool": tool,
            "args": args,
            "result": result,
            "ts": self._now_ts(),
            "meta": meta or {},
        }

    # ---- Reflexion Generation via Instructor ----
    @staticmethod
    def _generate_layered_reflections(
        self,
        agent,
        action: Dict[str, Any],
        result: Dict[str, Any],
    ) -> List[Reflection]:
        goal = getattr(agent, "mental_state", {}).get("goal", "N/A")
        strategy = getattr(agent, "current_strategy", "unknown")
        task_type = getattr(agent, "mental_state", {}).get("task_type", "general")
        fail_reason = result.get("error", "unknown failure")

        sys_prompt = (
            "You are a reflexion mechanism that produces THREE reflections (low / mid / high) "
            "to help the agent improve after a failed action. "
            "Return ONLY a JSON array of three objects matching the schema."
        )
        user_prompt = (
            f"Action attempted: {json.dumps(action, ensure_ascii=False)}\n"
            f"Failure: {fail_reason}\n"
            f"Goal: {goal}\n"
            f"Current strategy: {strategy}\n"
            "Generate reflections now."
        )
        llm = self._typed_model()
        try:
            models: List[ReflSchema] = llm.chat.completions.create(
                model="gpt-4o-mini",
                response_model=List[ReflSchema],
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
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
            # fallback heuristics
            return [
                Reflection(goal, "low", task_type, fail_reason, f"Verify parameters for action {action} are valid."),
                Reflection(goal, "mid", task_type, fail_reason, f"Consider switching reasoning strategy from {strategy}."),
                Reflection(goal, "high", task_type, fail_reason, "Meta‑policy bias detected; reinforce 'verify' strategy."),
            ]

    @staticmethod
    def _adapt_strategy_from_reflection(self, agent, refl: Reflection):
        """
        Based on reflection content, adjust 
        * prompt, 
        * reasoner, 
        * meta-policy.
        """
        level = refl.level.lower()
        suggestion_lc = refl.suggestion.lower()

        if level == "low":
            if hasattr(agent.reasoner, "injected_reflections"):
                agent.reasoner.injected_reflections.append(f"[Low-level Tip] {refl.suggestion}")
        elif level == "mid":
            # Attempt to detect strategy keyword in the suggestion
            if hasattr(agent, "reasoner_map"):
                for name in agent.reasoner_map:
                    if name.lower() in suggestion_lc:
                        try:
                            agent.current_strategy = name
                            agent.reasoner = agent.reasoner_map[name]()
                        except Exception as exc:
                            print(f"[Warning] unable to switch to strategy '{name}': {exc}")
                        break
        elif level == "high":
            meta_ctrl = getattr(agent, "meta_strategy", None)
            if meta_ctrl:
                # simple heuristic: penalise current, reinforce 'verify' if exists
                meta_ctrl.penalize(getattr(agent, "current_strategy", "unknown"), amount=0.1)
                if "verify" in getattr(agent, "reasoner_map", {}):
                    meta_ctrl.reinforce("verify", amount=0.05)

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

    # ---------- Immediate Learning ----------
    def immediate(self, agent, observation: str) -> None:
        evt = self._make_event(mtype="observation",
                               content=observation,
                               agent=agent,
                               context="perception")
        self.memory.write_event(evt)

    # ---------- Short-Term Learning ----------
    def short_term(
        self,
        agent,
        thought: str,
        action: Dict[str, Any],
        result: Dict[str, Any],
    ) -> None:
        # 1) write episodic trace
        trace_txt = (
            f"[THOUGHT] {thought}\n[ACTION] {json.dumps(action, ensure_ascii=False)}\n"
            f"[RESULT] {json.dumps(result, ensure_ascii=False)}"
        )
        self.memory.write_event(
            self._make_event(mtype="episodic", content=trace_txt, agent=agent, context="reasoning")
        )
        self._sum_ctr += 1

        # 2) skip reflections if no error
        if "error" not in result:
            return

        # 3) cadence gate
        self._refl_ctr += 1
        if self._refl_ctr % self.reflect_every != 0:
            return

        # 4) generate layered reflections
        for refl in self._generate_layered_reflections(agent, action, result):
            rjson = refl.to_json()
            if self.filter_fn and not self.filter_fn(rjson):
                continue

            # a) memory & pools
            self.memory.write_event(
                self._make_event(
                    mtype="reflection",
                    content=json.dumps(rjson, ensure_ascii=False),
                    agent=agent,
                    context="reflection",
                )
            )
            self.reflections.add(level=refl.level, content=refl.suggestion, meta=rjson)
            self.retriever.add(text=refl.suggestion, payload=rjson)

            # b) prompt injection
            if hasattr(agent.reasoner, "injected_reflections"):
                agent.reasoner.injected_reflections.append(f"[{refl.level.upper()}] {refl.suggestion}")

            # c) **NEW** – adapt meta‑strategy
            self._adapt_strategy_from_reflection(agent, refl)

    # ---------- Long-Term Learning ----------
    def long_term(self,
                  agent,
                  *,
                  task_completed: bool = False
                  ) -> None:
        if task_completed and hasattr(agent, "task_id"):
            try:
                self.memory.complete_task(agent.task_id, summarize=False)
            except Exception as exc:
                print(f"[Warning] long_term completion failed: {exc}")
            return  # full lifecycle handled by MemoryModule

        if self._sum_ctr < self.summarise_every:
            return
        self._sum_ctr = 0

        episodic_texts: List[str] = []
        hits = self.memory.stm.query("episodic", k=self.summarise_every) if self.memory else []
        for h in hits:
            episodic_texts.append(h["text"])
        if not episodic_texts:
            return

        summary_prompt = (
            "You are an assistant compressing agent experience.\n"
            "Given the recent reasoning traces, extract key lessons as bullet points.\n\n" + "\n".join(episodic_texts)
        )
        summary = agent.llm.predict(summary_prompt).strip()
        self.memory.write_event(
            self._make_event(mtype="summary",
                             content=summary,
                             agent=agent,
                             context="summary")
        )

        try:
            self.memory.learning.add_summary(agent.task_id, summary)
        except Exception as exc:
            print(f"[Warning] LongTermLearningMemory.add_summary failed: {exc}")

# ===================================================================
#                             CLASS: MultiTierLearningV2
# ===================================================================
class MultiTierLearningV2(LearningStrategy):
    def __init__(self,
                 memory: MemoryModule,
                 reflections: ReflectionPool,
                 retriever: SemanticRetriever,
                 *,
                 reflect_every: int = 1,
                 summarise_every: int = 50):
        self.memory = memory
        self.reflections = reflections
        self.retriever = retriever
        self.reflect_every = reflect_every
        self.summarise_every = summarise_every

        self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self._refl_ctr = 0
        self._sum_ctr = 0

    @staticmethod
    def _now_ts() -> float:
        return datetime.now(timezone.utc).timestamp()

    def immediate(self, agent, observation: str):
        record = EventRecord(
            task_id=agent.task_id,
            agent_id=agent.agent_id,
            type="observation",
            content=observation,
            context="perception",
            ts=self._now_ts(),
        )
        self.memory.write_event(record.model_dump())

    def short_term(self, agent, thought: str, action: Dict[str, Any], result: Dict[str, Any]):
        trace_txt = (
            f"[THOUGHT] {thought}\n[ACTION] {action}\n[RESULT] {result}"
        )

        record = EventRecord(
            task_id=agent.task_id,
            agent_id=agent.agent_id,
            type="episodic",
            content=trace_txt,
            context="reasoning",
            ts=self._now_ts(),
        )
        self.memory.write_event(record.model_dump())

        self._sum_ctr += 1

        # Reflection on error
        if "error" in result:
            self._refl_ctr += 1
            if self._refl_ctr % self.reflect_every == 0:
                reflection = {
                    "level": "action",
                    "content": f"Failed action: {action} | error: {result.get('error')}",
                }
                record = EventRecord(
                    task_id=agent.task_id,
                    agent_id=agent.agent_id,
                    type="reflection",
                    content=reflection["content"],
                    context="reflection",
                    ts=self._now_ts(),
                )
                self.memory.write_event(record.model_dump())

                self.reflections.add("action", reflection["content"], meta={})

    def long_term(self, agent, *, task_completed: bool = False):
        if task_completed:
            try:
                self.memory.complete_task(agent.task_id, summarize=True)
            except Exception as exc:
                print(f"[Warning] long_term complete_task failed: {exc}")

        if self._sum_ctr < self.summarise_every:
            return

        self._sum_ctr = 0

        hits = self.memory.retrieve_semantic("episodic", top_k=self.summarise_every)
        summary_texts = "\n".join(hits)

        prompt = (
            "You are a reflection agent. Summarize key lessons from the following traces:\n" + summary_texts
        )

        summary = agent.llm.predict(prompt).strip()

        record = EventRecord(
            task_id=agent.task_id,
            agent_id=agent.agent_id,
            type="summary",
            content=summary,
            context="summary",
            ts=self._now_ts(),
        )
        self.memory.write_event(record.dict())

        try:
            self.memory.learning.add_summary(agent.task_id, summary)
        except Exception as exc:
            print(f"[Warning] learning.add_summary failed: {exc}")

