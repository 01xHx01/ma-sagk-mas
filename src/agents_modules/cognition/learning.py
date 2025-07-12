# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Literal
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_item import MemoryItem
from src.prompts.prompt_registry import (
    SHORT_TERM_REFLECTION_PROMPT,
    CORRECTION_PAYLOAD_PROMPT,
    MID_FAILURE_ANALYSIS_PROMPT,
    META_STRATEGY_PROMPT,
    IMMEDIATE_FEWSHOT_PROMPT,
    LONG_TERM_SUMMARY_PROMPT
)
from config import (
    LOG_DIR,
)

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================

# ========== Pydantic Schema ==========
class ReflectionMeta(BaseModel):
    confidence: Optional[float] = Field(default=None)
    risk_level: Optional[str] = Field(default=None)
    additional_notes: Optional[str] = Field(default=None)

class Reflection(BaseModel):
    level: Literal["low", "mid", "high"]
    target: Literal["action", "strategy", "meta"]
    details: str
    suggestion: str
    update_target: Optional[Literal["world_model", "reasoner", "planner", "meta_strategy"]] = None
    meta_advice: Optional[MetaAdvice] = None
    meta: Optional[ReflectionMeta] = None

class FailureChainItem(BaseModel):
    reason: str
    correction: str

class FailureAnalysisSchema(BaseModel):
    failure_chain: List[FailureChainItem]
    suggested_strategy: str
    meta_advice: str

class CognitionReflectionSchema(BaseModel):
    level: Literal["low", "mid", "high"]
    target: Literal["action", "strategy", "meta"]
    details: str
    suggestion: str
    update_target: Optional[Literal["world_model", "reasoner", "planner", "meta_strategy"]] = None
    meta: Optional[ReflectionMeta] = None

class WorldModelCorrectionPayload(BaseModel):
    target: Literal["state", "transition"]
    action_name: str
    cognition_reflection: CognitionReflectionSchema
    memory_item: Optional[Dict[str, Any]] = None

class FeedbackItem(BaseModel):
    name: str
    suggested_reward: float

class MetaAdvice(BaseModel):
    reasoner_feedback: List[FeedbackItem]
    planner_feedback: List[FeedbackItem]
    notes: Optional[str] = None

class MetaStrategyAdviceSchema(BaseModel):
    details: str
    suggestion: str
    meta_advice: MetaAdvice

class LongTermSummarySchema(BaseModel):
    summary_text: str
    meta_strategy_suggestion: MetaStrategyAdviceSchema
    procedural_steps: List[Dict[str, Any]]

# ========== ImmediateLearningManager ==========
class ImmediateLearningManager:
    def __init__(self):
        self.fewshot_pool: List[Dict[str, Any]] = []
        self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")

    def add_fewshot(self, content: str, meta: Dict[str, Any]):
        embedding = self.embedding_model.encode(content, normalize_embeddings=True).tolist()
        entry = {
            "content": content,
            "meta": meta,
            "embedding": embedding,
            "id": f"fs_{len(self.fewshot_pool) + 1}"
        }
        self.fewshot_pool.append(entry)
        print(f"[Immediate] ✅ New few-shot added: {entry['id']}")

    def select_fewshots(self, perception_text: str, top_k: int = 3) -> List[str]:
        perception_emb = self.embedding_model.encode(perception_text, normalize_embeddings=True).tolist()

        def cosine_sim(v1, v2):
            return sum(a * b for a, b in zip(v1, v2)) / ((sum(a ** 2 for a in v1) ** 0.5) * (sum(b ** 2 for b in v2) ** 0.5) + 1e-8)

        scored = []
        for fs in self.fewshot_pool:
            score = cosine_sim(fs["embedding"], perception_emb)
            scored.append((fs["content"], score))

        scored.sort(key=lambda x: x[1], reverse=True)
        selected = [x[0] for x in scored[:top_k]]
        print(f"[Immediate] 🔎 Selected top-{top_k} few-shots.")
        return selected

# ===================================================================
#                             CLASS: LearningStrategy
# ===================================================================
class LearningStrategy(ABC):
    @abstractmethod
    def immediate(self, *args, **kwargs) -> Any: ...
    @abstractmethod
    def short_term(self, *args, **kwargs) -> Any: ...
    @abstractmethod
    def long_term(self, *args, **kwargs) -> Any: ...

# ===================================================================
#                             CLASS: MultiTierLearning
# ===================================================================
class MultiTierLearning(LearningStrategy):
    """
    * immediate – observation caching / few-shot
    * short_term – ReAct + Reflexion with hierarchical reflexions
    * long_term – episodic → semantic derivation (summaries/KG)
    """
    def __init__(
            self,
            immediate_mgr: ImmediateLearningManager,
            llm = None
    ):
        self.llm = llm
        self.immediate_mgr = immediate_mgr

    # ------------------------------------------------------------------ #
    #                       Immediate Learning
    # ------------------------------------------------------------------ #
    def immediate(
            self,
            refined_fewshots: List[str],
            strategy: str,
            task_type: str,
    ):
        new_fewshots = []
        for fs in refined_fewshots:
            parser = PydanticOutputParser(pydantic_object=Reflection)
            prompt = PromptTemplate(
                template=IMMEDIATE_FEWSHOT_PROMPT,
                input_variables=["reflection"],
                partial_variables={"format_instructions": parser.get_format_instructions()}
            )
            formatted_prompt = prompt.format(reflection=fs)
            output = self.llm.invoke(formatted_prompt)
            optimized_text = self._extract_content(output).strip()

            self.immediate_mgr.add_fewshot(optimized_text, meta={
                "strategy": strategy,
                "scenario": task_type,
                "source": "short_term_reflection"
            })
            new_fewshots.append(optimized_text)

        return {"fewshots": new_fewshots}

    # ------------------------------------------------------------------ #
    #                       Short-Term Learning
    # ------------------------------------------------------------------ #
    def short_term(
            self,
            thought: str,
            action: dict,
            result: dict,
            *,
            task_id: str,
            agent_id: str,
            strategy: str,
            task_type: str,
            level: str = "low",
            used_reasoner_name: str,
            used_planner_name: str,
            registered_reasoners: dict,
            reasoner_weights: dict,
            registered_planners: dict,
            planner_weights: dict,
    ) -> dict:
        """
        Unified short-term learning method with multi-level reflection.
        """

        # 生成 episodic item
        episodic_item = MemoryItem(
            agent_id=agent_id,
            task_id=task_id,
            type="episodic",
            content=f"[THOUGHT] {thought}\n[ACTION] {json.dumps(action, ensure_ascii=False)}\n[RESULT] {json.dumps(result, ensure_ascii=False)}",
            context="short_term_learning",
            ts=time.time(),
            meta={
                "strategy": strategy,
                "task_type": task_type,
                "errors": result.get("error", "none")
            }
        )

        # 根据 level 分层生成
        if level == "low":
            reflection_layer, correction_payload = self._generate_low_level_reflection(
                thought,
                action,
                result,
                task_type,
                strategy
            )
            meta_feedback = None
            notes = ""
        elif level == "mid":
            reflection_layer = self._generate_mid_level_reflection(
                thought,
                action,
                result,
                task_type,
                strategy
            )
            correction_payload = None
            meta_feedback = {
                "strategy": strategy,
                "suggested": reflection_layer.suggested_strategy,
                "reward": -0.1
            }
            notes = reflection_layer.meta_advice
        elif level == "high":
            reflection_layer, meta_feedback = self._generate_high_level_reflection(
                thought,
                action,
                result,
                task_type,
                agent_id,
                task_id,
                used_reasoner_name,
                used_planner_name,
                reasoner_weights,
                planner_weights
            )
            correction_payload = None
            notes = meta_feedback.notes or ""
        else:
            raise ValueError(f"Unsupported reflection level: {level}")

        return {
            "episodic_item": episodic_item,
            "reflection_layer": reflection_layer,
            "correction_payload": correction_payload,
            "meta_strategy_feedback": meta_feedback,
            "notes": notes
        }

    @staticmethod
    def _prompt_constructor(
            template,
            schema,
            thought,
            action,
            result,
            task_type,
            strategy
    ):
        parser = PydanticOutputParser(pydantic_object=schema)
        prompt = PromptTemplate(
            template=template,
            input_variables=["task_type", "strategy", "thought", "action", "result"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(
            task_type=task_type,
            strategy=strategy,
            thought=thought,
            action=json.dumps(action, ensure_ascii=False),
            result=json.dumps(result, ensure_ascii=False),
        )
        return parser, formatted_prompt

    # ========== low-level: correction payload ==========
    def _generate_low_level_reflection(
            self,
            thought,
            action,
            result,
            task_type,
            strategy
    ):
        parser, formatted_prompt = self._prompt_constructor(
            SHORT_TERM_REFLECTION_PROMPT,
            Reflection,
            thought,
            action,
            result,
            task_type,
            strategy
        )
        output = self.llm.invoke(formatted_prompt)
        reflection_layer = parser.parse(self._extract_content(output))

        # Correction payload
        cp_parser = PydanticOutputParser(pydantic_object=WorldModelCorrectionPayload)
        cp_prompt = PromptTemplate(
            template=CORRECTION_PAYLOAD_PROMPT,
            input_variables=["action_name", "reflection_json"],
            partial_variables={"format_instructions": cp_parser.get_format_instructions()}
        )
        cp_formatted = cp_prompt.format(
            action_name=action.get("name", "unknown_action"),
            reflection_json=reflection_layer.model_dump_json(),
        )
        cp_output = self.llm.invoke(cp_formatted)
        correction_payload = cp_parser.parse(self._extract_content(cp_output))

        return reflection_layer, correction_payload

    # ========== mid-level: reasoning reflection ==========
    def _generate_mid_level_reflection(
            self,
            thought,
            action,
            result,
            task_type,
            strategy):
        parser, formatted_prompt = self._prompt_constructor(
            MID_FAILURE_ANALYSIS_PROMPT,
            FailureAnalysisSchema,
            thought,
            action,
            result,
            task_type,
            strategy
        )
        output = self.llm.invoke(formatted_prompt)
        analysis = parser.parse(self._extract_content(output))
        return analysis

    # ========== high-level: meta-strategy reflection ==========
    def _generate_high_level_reflection(
            self,
            thought,
            action,
            result,
            task_type,
            agent_id,
            task_id,
            used_reasoner_name,
            used_planner_name,
            reasoner_weights,
            planner_weights
    ):
        reasoner_text = "\n".join([f"- {k}: {v:.2f}" for k, v in reasoner_weights.items()])
        planner_text = "\n".join([f"- {k}: {v:.2f}" for k, v in planner_weights.items()])

        parser = PydanticOutputParser(pydantic_object=MetaStrategyAdviceSchema)
        prompt = PromptTemplate(
            template=META_STRATEGY_PROMPT,
            input_variables=[
                "task_type",
                "task_id",
                "agent_id",
                "used_reasoner_name",
                "reasoner_text",
                "used_planner_name",
                "planner_text",
                "thought",
                "action",
                "result"
            ],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )

        meta_prompt = prompt.format(
            task_type=task_type,
            task_id=task_id,
            agent_id=agent_id,
            used_reasoner_name=used_reasoner_name,
            used_planner_name=used_planner_name,
            reasoner_text=reasoner_text,
            planner_text=planner_text,
            thought=thought,
            action=json.dumps(action, ensure_ascii=False),
            result=json.dumps(result, ensure_ascii=False),
        )

        output = self.llm.invoke(meta_prompt)
        parsed = parser.parse(self._extract_content(output))

        reflection_layer = Reflection(
            level="high",
            target="meta",
            details=parsed.details,
            suggestion=parsed.suggestion,
            meta_advice=parsed.meta_advice,
        )
        meta_feedback = parsed.meta_advice
        return reflection_layer, meta_feedback

    # ------------------------------------------------------------------ #
    #                       Long-Term Learning
    # ------------------------------------------------------------------ #
    def long_term(
            self,
            episodes,
            *,
            task_id,
            agent_id,
    ) -> Dict[str, Any]:
        trajectory_text = "\n".join(
            [f"Task {item.task_id}, "
             f"Strategy: {item.meta.get('strategy')}, "
             f"Errors: {item.meta.get('errors')}" for
             item in episodes]
        )

        parser = PydanticOutputParser(pydantic_object=LongTermSummarySchema)
        prompt = PromptTemplate(
            template=LONG_TERM_SUMMARY_PROMPT,
            input_variables=["trajectory"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(trajectory=trajectory_text)
        output = self.llm.invoke(formatted_prompt)
        print("===== LLM Raw Output =====")
        print(self._extract_content(output))
        parsed = parser.parse(self._extract_content(output))

        long_term_item = MemoryItem(
            agent_id=agent_id,
            task_id=task_id,
            type="summary",
            content=parsed.summary_text,
            context="long_term_learning",
            ts=time.time(),
            meta={"meta_strategy_suggestion": parsed.meta_strategy_suggestion,
                  "procedural_steps": parsed.procedural_steps}
        )

        return {
            "long_term_item": long_term_item,
            "procedural_steps": parsed.procedural_steps,
            "meta_strategy_suggestion": parsed.meta_strategy_suggestion
        }
    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_content(output: Any) -> str:
        text = output.content if hasattr(output, "content") else output
        return text.replace("\\_", "_")
