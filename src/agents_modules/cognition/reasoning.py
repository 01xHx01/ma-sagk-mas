# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import random
import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from tempfile import template
from typing import Dict, Any, List, Optional, Type, Annotated
from pathlib import Path
from pydantic import BaseModel

# ========== Third-Party Packages ==========
from langchain.base_language import BaseLanguageModel
from langchain.prompts import PromptTemplate
from langchain.chains import (
    LLMChain,
    LLMCheckerChain,
    MultiPromptChain,
)
from langchain.agents import AgentExecutor, create_react_agent
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

try:
    from dspy import (
        dspy,
        LM,
        ChainOfThought,
        ReAct,
        Predict,
        Signature,
        InputField,
        OutputField,
        BestOfN,
        ChainOfThoughtWithHint,
        MultiChainComparison,
    )
    _DSPY_AVAILABLE = True
except ImportError:
    dspy = None
    LM = None
    ChainOfThought = None
    ReAct = None
    Predict = None
    Signature = None
    InputField = None
    OutputField = None
    BestOfN = None
    ChainOfThoughtWithHint = None
    MultiChainComparison = None
    _DSPY_AVAILABLE = False

# ========== Internal Application Modules ==========
from src.prompts.prompt_registry import (
    COT_REASONING_PROMPT,
    TOT_REASONING_PROMPT,
)
from config import ENV, DEFAULT_COT_PROMPT, PROMPTS_PATHS

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

api_key = ENV["OPENAI_API_KEY"]

if _DSPY_AVAILABLE and not dspy.settings.lm:
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in .env")
    dspy.settings.configure(lm=dspy.LM(model="gpt-4o",api_key=api_key))

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
IntermediateSteps = Annotated[List[Dict[str, Any]], "intermediate_steps"]

def extract_content(out: Any) -> str:
    return out.content if hasattr(out, "content") else str(out)


def thought_convertion(
        schema,
        ctx,
        final_text
):
    base_parser = PydanticOutputParser(pydantic_object=schema)
    parser = OutputFixingParser.from_llm(parser=base_parser, llm=ctx["llm"])
    prompt = PromptTemplate(
        template="Strictly convert the following text into a JSON object matching the schema exactly."
                 "Output ONLY the JSON object, no explanation."
                 "\n\nImportant: {available_steps}"
                 "\n\nText: {text}"
                 "\n\n{format_instructions}",
        input_variables=["text","available_steps"],
        partial_variables={
            "format_instructions": parser.get_format_instructions().replace("{", "{{").replace("}", "}}")}
    )
    formatted_prompt = prompt.format(
        text=final_text,
        available_steps = ctx.get("external").get("available_steps")
    )
    logger.debug(f"[CoTReasoner] Formatted schema conversion prompt length: {len(formatted_prompt)} characters")

    llm_response = ctx["llm"].invoke(formatted_prompt)
    content = extract_content(llm_response)
    logger.debug(f"[CoTReasoner] LLM response for schema conversion length: {len(content)} characters")

    try:
        schema_obj = parser.parse(content)
        logger.info("[CoTReasoner] Schema-based decision successfully parsed.")
        return schema_obj.dict()
    except Exception as e:
        logger.error(f"[CoTReasoner] Failed to parse into schema: {e}")
        raise

class ThoughtProcess(BaseModel):
    reasoning_steps: List[Any]
    final_answer: str
    meta: Optional[Dict[str, Any]] = None

# ===================================================================
#                             ABSTRACT_CLASS: ReasoningStrategy
# ===================================================================
class ReasoningStrategy(ABC):
    @abstractmethod
    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str: ...
    @abstractmethod
    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]: ...

# ===================================================================
#                             CLASS: MemoryAwareReasoner
# ===================================================================
class MemoryAwareReasoner(ReasoningStrategy):
    """
    A mix-in / base-class that provides:
      • recent_examples (few-shot cache)
      • injected_reflections support
      • automatic memory snippet retrieval
      • helper to build prompt prefix
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            few_shot_window: int = 5
    ):
        self.recent_examples: List[str] = []
        self._few_shot_window = few_shot_window
        self.injected_reflections: List[str] = []
        logger.info(f"[MemoryAwareReasoner] Initialized with few-shot window: {few_shot_window}")

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    @staticmethod
    def gather_context(
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if ctx is None:
            ctx = {}

        ctx.setdefault("few_shots", [])
        ctx.setdefault("context_snips", [])
        ctx.setdefault("external", {})
        ctx.setdefault("last_reflection", [])

        memory_snips = ctx.get("context_snips", [])
        reflections = ctx.get("last_reflection", [])
        few_shots = ctx.get("few_shots", [])
        external = ctx.get("external", {})

        gathered = {
            "memory": memory_snips,
            "reflections": reflections,
            "few_shot": few_shots,
            "external": external,
        }
        logger.debug(f"[MemoryAwareReasoner] Gathered context: memory={len(memory_snips)}, reflections={len(reflections)}, few_shot={len(few_shots)}, external_keys={list(external.keys())}")
        return gathered

    @staticmethod
    def format_prefix(ctx: Dict[str, Any]) -> str:
        """The collected contexts are concatenated into a text prefix."""
        sections: List[str] = []

        if ctx["few_shot"]:
            examples_str = "\n".join(ctx["few_shot"])
            sections.append(f"Examples:\n{examples_str}")

        if ctx["reflections"]:
            refl_str = "\n".join(ctx["reflections"])
            sections.append(f"Past similar failures:\n{refl_str}")

        if ctx["memory"]:
            mem_str = "\n".join(ctx["memory"])
            sections.append(f"Relevant knowledge:\n{mem_str}")

        if ctx["external"]:
            ext_str = "\n".join(str(x) for x in ctx["external"])
            sections.append(f"Relevant knowledge:\n{ext_str}")

        prefix = "\n\n".join(sections) + ("\n\n" if sections else "")
        logger.debug(f"[MemoryAwareReasoner] Formatted prefix length: {len(prefix)} characters")
        return prefix

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> ThoughtProcess:
        raise NotImplementedError()

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        raise NotImplementedError()

# ===================================================================
#                             CLASS: Handwritten reasoners
# ===================================================================

# ========== CoT ==========
class CoTReasoner(MemoryAwareReasoner):
    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> ThoughtProcess:
        logger.info(f"[CoTReasoner] Starting think() for observation: {observation[:60]}...")

        cpack = self.gather_context(ctx)
        prefix = self.format_prefix(cpack)

        base_parser = PydanticOutputParser(pydantic_object=ThoughtProcess)
        parser = OutputFixingParser.from_llm(parser=base_parser,llm=ctx["llm"])
        prompt = PromptTemplate(
            template=COT_REASONING_PROMPT,
            input_variables=["prefix", "observation"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formated_prompt = prompt.format(
            prefix = prefix,
            observation = observation
        )
        logger.debug(f"[CoTReasoner] Formatted prompt length: {len(formated_prompt)} characters")

        llm_response = ctx["llm"].invoke(formated_prompt)
        content = extract_content(llm_response)
        logger.debug(f"[CoTReasoner] LLM response length: {len(content)} characters")
        try:
            thought_process = parser.parse(content)
        except Exception as e:
            logger.error(f"[CoTReasoner] Failed to parse LLM output: {e}")
            raise

        logger.info(f"[CoTReasoner] Think step completed. Parsed successfully.")
        return thought_process

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[CoTReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[CoTReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[CoTReasoner] Decision constructed and returned without schema.")
        return decision

# ========== ToT ==========
class ToTReasoner(MemoryAwareReasoner):
    def __init__(self, beam: int = 3, depth: int = 3):
        super().__init__()
        self.beam = beam
        self.depth = depth
        self.prompt_template = TOT_REASONING_PROMPT
        logger.info(f"[ToTReasoner] Initialized with beam={beam}, depth={depth}")

    def _expand(
            self,
            prefix: str,
            state: str,
            obs: str,
            ctx: Dict[str, Any]
    ) -> List[ThoughtProcess]:
        logger.debug(f"[ToTReasoner] Expanding state: {state[:50]}...")

        base_parser = PydanticOutputParser(pydantic_object=ThoughtProcess)
        paser = OutputFixingParser.from_llm(parser=base_parser,llm=ctx["llm"])

        prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["prefix", "observation", "state"],
            partial_variables={"format_instructions": paser.get_format_instructions()}
        )

        formatted_prompt = prompt.format(prefix=prefix, observation=obs, state=state)
        llm_output = ctx["llm"].invoke(formatted_prompt)
        content = extract_content(llm_output)

        try:
            parsed_obj = paser.parse(content)
            return [parsed_obj]
        except Exception as e:
            logger.warning(f"[ToTReasoner] Parse failed, fallback to raw lines: {e}")
            fallback_steps = [ln.strip() for ln in content.split("\n") if ln.strip()]
            final_ans = fallback_steps[-1] if fallback_steps else ""
            fallback_thought = ThoughtProcess(reasoning_steps=fallback_steps, final_answer=final_ans)
            return [fallback_thought]

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[ToTReasoner] Starting think() for observation: {observation[:60]}...")

        cpack = self.gather_context(ctx)
        prefix = self.format_prefix(cpack)

        initial_thought = ThoughtProcess(reasoning_steps=[], final_answer="")
        frontier: List[tuple[ThoughtProcess, float]] = [(initial_thought, 0.0)]
        logger.debug(f"[ToTReasoner] Initial frontier: {frontier}")

        for level in range(self.depth):
            logger.debug(f"[ToTReasoner] Expanding level {level + 1}/{self.depth}")
            cand_list: List[tuple[ThoughtProcess, float]] = []

            for state_obj, _ in frontier:
                expansions = self._expand(prefix, state_obj.final_answer, observation, ctx)
                for cand in expansions:
                    score = random.random()  # Placeholder for actual score (e.g., model log-prob)
                    cand_list.append((cand, score))
                    logger.debug(f"[ToTReasoner] "
                                 f"Candidate: {cand.final_answer[:50]}..., "
                                 f"Score: {score:.4f}")

            # Keep top `beam` candidates
            frontier = sorted(cand_list, key=lambda x: x[1], reverse=True)[:self.beam]
            logger.debug(
                f"[ToTReasoner] Frontier after level {level + 1}: "
                f"{[(cand.final_answer[:30], round(sc, 3)) for cand, sc in frontier]}"
            )

        final_thought = frontier[0][0] if frontier else ThoughtProcess(reasoning_steps=[], final_answer="")
        logger.info(f"[ToTReasoner] Think step completed. Final answer: {final_thought.final_answer[:60]}...")
        return final_thought

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[ToTReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[ToTReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[ToTReasoner] Decision constructed and returned without schema.")
        return decision

# ===================================================================
# DSPy-based reasoners
# ===================================================================
 
# ========== Signatures ==========
if _DSPY_AVAILABLE:
    class CoTSignature(Signature):
        question:  str = InputField(desc="The question or problem to solve.")
        rationale: str = OutputField(desc="Step-by-step reasoning.")
        answer:    str = OutputField(desc="Final answer.")

    class ReActSignature(Signature):
        question: str = InputField(desc="Query requiring reasoning and tool usage.")
        answer:   str = OutputField(desc="Final response after tool calls.")

    class VerifySignature(Signature):
        question:  str = InputField(desc="Question that needs verified reasoning.")
        rationale: str = OutputField(desc="Detailed verification or proof.")
        answer:    str = OutputField(desc="Verified final answer.")

    class HintedSignature(Signature):
        question: str = InputField(desc="Question to answer.")
        hint:     str = InputField(desc="Helpful hint or background info.")
        answer:   str = OutputField(desc="Answer using the hint.")

    class MultiChainCompareSignature(Signature):
        question: str = InputField(desc="Problem to solve via multiple chains.")
        answer:   str = OutputField(desc="Best answer after chain comparison.")
        
# ========== DSPy Base Wrapper ==========
class DSPyReasonerBase(MemoryAwareReasoner):
    def __init__(self):
        super().__init__()
        if not _DSPY_AVAILABLE:
            raise RuntimeError("DSPy not installed; cannot use DSPy reasoners.")
        if not getattr(dspy.settings, "lm", None):
            dspy.settings.configure(lm=LM(model="gpt-4o", api_key=api_key))
            
# ========== DSPy-CoT ==========
class DSPyCoTReasoner(DSPyReasonerBase):
    def __init__(self):
        super().__init__()
        self.program = ChainOfThought(signature=CoTSignature)
        logger.info("[DSPyCoTReasoner] Initialized with DSPy ChainOfThought program.")

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[DSPyCoTReasoner] Starting think() for observation: {observation[:60]}...")

        context_pack = self.gather_context(ctx)
        prefix = self.format_prefix(context_pack)
        question = prefix + observation

        logger.debug(f"[DSPyCoTReasoner] Full question length: {len(question)} characters.")

        res = self.program(question=question)
        rationale = getattr(res, "rationale", "")
        answer = getattr(res, "answer", "")

        logger.debug(f"[DSPyCoTReasoner] Rationale length: {len(rationale)}. Answer: {answer[:50]}...")

        reasoning_steps = rationale.split("\n") if rationale else []
        tp = ThoughtProcess(reasoning_steps=reasoning_steps, final_answer=answer)
        logger.info(f"[DSPyCoTReasoner] Think step completed. Returning combined output.")

        return tp

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[DSPyCoTReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[DSPyCoTReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[DSPyCoTReasoner] Decision constructed and returned without schema.")
        return decision
    
# ========== DSPy-ReAct ==========    
class DSPyReActReasoner(DSPyReasonerBase):
    def __init__(self, tools: Optional[list] = None):
        super().__init__()
        self.agent = ReAct(
            signature=ReActSignature,
            tools=tools or [],
            max_iters=5
        )
        logger.info(f"[DSPyReActReasoner] Initialized with tools: {tools if tools else '[]'}, max_iters=5")

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[DSPyReActReasoner] Starting think() for observation: {observation[:60]}...")

        context_pack = self.gather_context(ctx)
        prefix = self.format_prefix(context_pack)
        question = prefix + observation

        logger.debug(f"[DSPyReActReasoner] Full question length: {len(question)} characters.")

        res = self.agent(question=question)
        answer = getattr(res, "answer", None)

        if answer:
            logger.debug(f"[DSPyReActReasoner] Received answer length: {len(answer)}.")
        else:
            logger.warning("[DSPyReActReasoner] No answer attribute found on agent result, fallback to str(res).")

        steps = [answer] if answer else []
        logger.info(f"[DSPyReActReasoner] Think step completed.")

        return ThoughtProcess(reasoning_steps=steps, final_answer=answer)

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[DSPyReActReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[DSPyReActReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[DSPyReActReasoner] Decision constructed and returned without schema.")
        return decision

# ========== DSPy-CoV ==========    
class DSPyVerifyReasoner(DSPyReasonerBase):
    def __init__(self):
        super().__init__()
        self.solve = Predict(VerifySignature)
        logger.info("[DSPyVerifyReasoner] Initialized with VerifySignature Predict program.")

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[DSPyVerifyReasoner] Starting think() for observation: {observation[:60]}...")

        context_pack = self.gather_context(ctx)
        prefix = self.format_prefix(context_pack)
        question = prefix + observation

        logger.debug(f"[DSPyVerifyReasoner] Full question length: {len(question)} characters.")

        res = self.solve(question=question)
        rationale = getattr(res, "rationale", "")
        answer = getattr(res, "answer", "")

        logger.debug(f"[DSPyVerifyReasoner] Rationale length: {len(rationale)}. Answer: {answer[:50]}...")

        steps = rationale.split("\n") if rationale else []
        logger.info(f"[DSPyVerifyReasoner] Think step completed. Answer length: {len(answer)}.")

        return ThoughtProcess(reasoning_steps=steps, final_answer=answer)

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[DSPyVerifyReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[DSPyVerifyReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[DSPyVerifyReasoner] Decision constructed and returned without schema.")
        return decision

# ========== DSPy-Best-of-N Reasoner ==========
class DSPyBestOfNReasoner(MemoryAwareReasoner):
    def __init__(self, k=5, threshold=0.0):
        super().__init__()
        self.best = None
        self.k = k
        self.threshold = threshold
        logger.info(f"[DSPyBestOfNReasoner] Initialized with k={k}, threshold={threshold}")

    def _init(self):
        logger.info("[DSPyBestOfNReasoner] Initializing BestOfN strategy...")

        base = ChainOfThought(signature=CoTSignature)

        def reward_fn(example, pred) -> float:
            score = 1.0 if pred.answer.strip() else 0.0
            logger.debug(f"[DSPyBestOfNReasoner] Reward function score: {score} (Answer present: {bool(pred.answer.strip())})")
            return score

        self.best = BestOfN(
            module=base,
            N=self.k,
            reward_fn=reward_fn,
            threshold=self.threshold
        )
        logger.info("[DSPyBestOfNReasoner] BestOfN module initialized.")

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[DSPyBestOfNReasoner] Starting think() for observation: {observation[:60]}...")

        if self.best is None:
            logger.debug("[DSPyBestOfNReasoner] BestOfN not initialized yet, calling _init()")
            self._init()

        context_pack = self.gather_context(ctx)
        prefix = self.format_prefix(context_pack)
        prompt = prefix + observation

        logger.debug(f"[DSPyBestOfNReasoner] Prompt length: {len(prompt)} characters.")

        res = self.best(question=prompt)
        answer = getattr(res, "answer", "")
        steps = [answer] if answer else []
        logger.debug(f"[DSPyBestOfNReasoner] Selected best answer length: {len(answer)}")
        logger.info("[DSPyBestOfNReasoner] Think step completed.")

        return ThoughtProcess(reasoning_steps=steps, final_answer=answer)

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[DSPyBestOfNReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[DSPyBestOfNReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[DSPyBestOfNReasoner] Decision constructed and returned without schema.")
        return decision

# ========== DSPy-MultiChainComparison ==========
class DSPyMultiChainCompareReasoner(DSPyReasonerBase):
    def __init__(self, n_chains=3):
        super().__init__()
        self.n = n_chains
        self.compare: MultiChainComparison | None = None
        self.generator = None
        logger.info(f"[DSPyMultiChainCompareReasoner] Initialized with n_chains={n_chains}")

    def _init(self):
        logger.info("[DSPyMultiChainCompareReasoner] Initializing generator and comparison modules...")
        self.compare = MultiChainComparison(signature=MultiChainCompareSignature)
        self.generator = ChainOfThought(signature=MultiChainCompareSignature)
        logger.info("[DSPyMultiChainCompareReasoner] Modules initialized.")

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[DSPyMultiChainCompareReasoner] Starting think() for observation: {observation[:60]}...")

        if self.compare is None:
            logger.debug("[DSPyMultiChainCompareReasoner] Modules not initialized yet, calling _init()")
            self._init()

        context_pack = self.gather_context(ctx)
        prefix = self.format_prefix(context_pack)
        prompt = prefix + observation

        logger.debug(f"[DSPyMultiChainCompareReasoner] Prompt length: {len(prompt)} characters.")

        completions = []
        for i in range(self.n):
            res = self.generator(question=prompt)
            completions.append(res)
            logger.debug(f"[DSPyMultiChainCompareReasoner] Generated chain {i+1}/{self.n}: "
                         f"Rationale length: {len(getattr(res, 'rationale', ''))}, Answer: {getattr(res, 'answer', '')[:50]}...")

        logger.info("[DSPyMultiChainCompareReasoner] All chains generated, starting comparison...")

        result = self.compare(question=prompt, completions=completions)
        final_answer = getattr(result, "answer", "")
        logger.debug(f"[DSPyMultiChainCompareReasoner] Selected final answer length: {len(final_answer)}")
        logger.info("[DSPyMultiChainCompareReasoner] Think step completed.")

        steps = [getattr(c, "rationale", "") for c in completions]

        return ThoughtProcess(reasoning_steps=steps, final_answer=final_answer)

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[DSPyMultiChainCompareReasoner] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[DSPyMultiChainCompareReasoner] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[DSPyMultiChainCompareReasoner] Decision constructed and returned without schema.")
        return decision

# ===================================================================
# Lang-based reasoners
# ===================================================================
class _LCMixin(ReasoningStrategy):
    """
    Mixin that lazily initialises its LangChain object using the ctx['llm'] singleton.
    Subclasses must implement `_build_chain(llm)` returning a LangChain **runnable** exposing `.invoke()` or `.run()`.
    """

    _chain = None  # cached per-instance

    def _ensure_chain(self, ctx: Dict[str, Any]):
        if self._chain is None:
            logger.info("[_LCMixin] Chain not initialized, building now...")
            llm: BaseLanguageModel = ctx["llm"]
            self._chain = self._build_chain(llm)
            logger.info("[_LCMixin] Chain initialized successfully.")
        else:
            logger.debug("[_LCMixin] Reusing existing chain.")
        return self._chain

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[_LCMixin] Starting think() for observation: {observation[:60]}...")

        ctx.setdefault("context_snips", [])
        ctx.setdefault("external", {})
        ctx.setdefault("last_reflection", None)
        ctx.setdefault("llm", None)

        chain = self._ensure_chain(ctx)
        ctx_text = self._gather_context_text(ctx)
        logger.debug(f"[_LCMixin] Context snippets joined, total length: {len(ctx_text)} characters.")

        # Determine input variables
        ivars: set[str] = set()
        if hasattr(chain, "prompt") and hasattr(chain.prompt, "input_variables"):
            ivars = set(chain.prompt.input_variables)
            logger.debug(f"[_LCMixin] Detected chain input variables: {ivars}")

        payload: Dict[str, Any] = {}
        if "question" in ivars:
            payload["question"] = observation
        elif "input" in ivars:
            payload["input"] = observation
        elif ivars:
            fallback_var = next(iter(ivars))
            payload[fallback_var] = observation
            logger.warning(f"[_LCMixin] Fallback: using '{fallback_var}' as input variable.")

        if "context" in ivars:
            payload["context"] = ctx_text
        elif "memory" in ivars:
            payload["memory"] = ctx_text

        logger.debug(f"[_LCMixin] Final payload: {payload}")

        # Run or invoke
        if hasattr(chain, "run"):
            logger.info("[_LCMixin] Using chain.run()")
            result = chain.run(**payload)
        else:
            logger.info("[_LCMixin] Using chain.invoke()")
            result = chain.invoke(payload)

        content = extract_content(result).strip()
        logger.debug(f"[_LCMixin] Result content length: {len(content) if content else 0}")

        step_matches = re.findall(r"(Step\s*\d+:[^\n]*)", content)
        if step_matches:
            reasoning_steps = [s.strip() for s in step_matches]
        else:
            reasoning_steps = [l.strip() for l in content.split("\n") if l.strip()]

        tp = ThoughtProcess(reasoning_steps=reasoning_steps, final_answer=content)
        logger.info("[_LCMixin] Think step completed.")
        return tp

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[_LCMixin] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[_LCMixin] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[_LCMixin] Decision constructed and returned without schema.")
        return decision

    def _build_chain(self, llm: BaseLanguageModel):
        raise NotImplementedError  # Must be implemented by subclasses

    def _gather_context_text(self, ctx: Dict[str, Any]) -> str:
        memory_snips: List[str] = ctx.get("context_snips", [])
        reflections = getattr(self, "last_reflection", [])
        few_shots = getattr(self, "few_shots", [])[-getattr(self, "_few_shot_window", 5):]
        external = ctx.get("external", {})

        sections: List[str] = []

        if few_shots:
            examples_str = "\n".join(few_shots)
            sections.append(f"### Few-shot examples ###\n{examples_str}")

        if reflections:
            refl_str = "\n".join(reflections)
            sections.append(f"### Reflections ###\n{refl_str}")

        if memory_snips:
            mem_str = "\n".join(memory_snips)
            sections.append(f"### Memory snippets ###\n{mem_str}")

        if external:
            external_str = "\n".join(f"{k}: {v}" for k, v in external.items())
            sections.append(f"### External rules ###\n{external_str}")

        ctx_text = "\n\n".join(sections)
        logger.debug(f"[_LCMixin] Assembled ctx_text length: {len(ctx_text)} characters")
        return ctx_text

# ========== CoTReasonerLC ==========
class CoTReasonerLC(_LCMixin):
    """One-shot Chain-of-Thought."""

    def __init__(self, prompt: Optional[PromptTemplate] = None):
        self.prompt = prompt or DEFAULT_COT_PROMPT
        super().__init__()
        logger.info("[CoTReasonerLC] Initialized with provided or default prompt.")

    def _build_chain(self, llm: BaseLanguageModel):
        logger.info("[CoTReasonerLC] Building LangChain chain (prompt | llm).")
        chain = self.prompt | llm
        logger.debug(f"[CoTReasonerLC] Prompt input variables: {getattr(self.prompt, 'input_variables', [])}")
        return chain

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[CoTReasonerLC] Starting think() for observation: {observation[:60]}...")

        chain = self._ensure_chain(ctx)
        payload = {"context": ctx, "question": observation}
        logger.debug(f"[CoTReasonerLC] Payload keys: {list(payload.keys())}")

        result = chain.invoke(payload)
        content = extract_content(result).strip()
        logger.debug(f"[CoTReasonerLC] Result length: {len(content) if content else 0}")

        steps = content.split("\n") if content else []
        logger.info("[CoTReasonerLC] Think step completed.")

        return ThoughtProcess(reasoning_steps=steps, final_answer=content)

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[CoTReasonerLC] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[CoTReasonerLC] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[CoTReasonerLC] Decision constructed and returned without schema.")
        return decision

# ========== TreeOfThoughtReasonerLC ==========
class TreeOfThoughtReasonerLC(_LCMixin):
    """Beam/DFS Tree-of-Thought search; impl via ToTChain."""

    def __init__(self, k_rounds: int = 5):
        self.k_rounds = k_rounds
        super().__init__()
        logger.info(f"[TreeOfThoughtReasonerLC] Initialized with k_rounds={k_rounds}")

    def _build_chain(self, llm: BaseLanguageModel):
        logger.info("[TreeOfThoughtReasonerLC] Building chain with default step-by-step prompt.")
        prompt = PromptTemplate.from_template(
            "You are a helpful reasoning agent. "
            "Solve this step by step: {question}, and finish with 'Final Answer: ...'"
        )
        chain = prompt | llm
        logger.debug(f"[TreeOfThoughtReasonerLC] Prompt input variables: {getattr(prompt, 'input_variables', [])}")
        return chain

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[TreeOfThoughtReasonerLC] Starting think() for observation: {observation[:60]}...")

        chain = self._ensure_chain(ctx)
        payload = {"question": observation}
        logger.debug(f"[TreeOfThoughtReasonerLC] Payload: {payload}")

        generations = []

        for i in range(self.k_rounds):
            if hasattr(chain, "run"):
                out = chain.run(**payload)
            else:
                out = chain.invoke(payload)

            content = extract_content(out).strip()
            logger.debug(f"[TreeOfThoughtReasonerLC] Chain run output (round {i + 1}): {content[:80]}...")
            generations.append(content)

        logger.info(f"[TreeOfThoughtReasonerLC] Generated {len(generations)} candidates.")
        logger.debug(f"[TreeOfThoughtReasonerLC] All candidates: {generations}")

        counter = Counter(generations)
        most_common, count = counter.most_common(1)[0]

        logger.info(f"[TreeOfThoughtReasonerLC] Selected final answer: '{most_common[:60]}...' (votes: {count})")

        final_marker = "Final Answer:"
        if final_marker in most_common:
            parts = most_common.split(final_marker)
            reasoning_text = parts[0].strip()
            final_answer = parts[1].strip()
            reasoning_steps = [step.strip() for step in reasoning_text.split("\n") if step.strip()]
        else:
            final_answer = most_common
            reasoning_steps = most_common.split("\n") if most_common else []

        tp = ThoughtProcess(reasoning_steps=reasoning_steps, final_answer=final_answer)

        logger.info("[TreeOfThoughtReasonerLC] Think step completed. Returning ThoughtProcess.")
        return tp

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[TreeOfThoughtReasonerLC] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[TreeOfThoughtReasonerLC] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[TreeOfThoughtReasonerLC] Decision constructed and returned without schema.")
        return decision

# ========== ReActReasonerLC ==========
class ReActReasonerLC(_LCMixin):
    def __init__(self, tools: Optional[List[Any]] = None):
        self.tools = tools or []
        super().__init__()
        logger.info(f"[ReActReasonerLC] Initialized with {len(self.tools)} tools.")

    def _build_chain(self, llm: BaseLanguageModel):
        logger.info("[ReActReasonerLC] Building ReAct chain with custom prompt and tools.")

        react_prompt = PromptTemplate.from_template(
            """
            Answer the following question as best you can. You have access to the following tools:
            Context: {context}

            {tools}

            Available tool names: {tool_names}
            Use the following format:

            Question: {input}
            Thought: you should always think about what to do
            Action: the action to take, should be one of [{tool_names}]
            Action Input: the input to the action
            Observation: the result of the action
            ... (this Thought/Action/Action Input/Observation can repeat N times)
            Thought: I now know the final answer
            Final Answer: the final answer to the original question

            {agent_scratchpad}
            """
        )

        agent = create_react_agent(
            llm=llm,
            tools=self.tools,
            prompt=react_prompt
        )
        logger.info("[ReActReasonerLC] ReAct agent created.")

        executor = AgentExecutor(agent=agent, tools=self.tools, verbose=False)
        logger.info("[ReActReasonerLC] AgentExecutor initialized.")
        return executor

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[ReActReasonerLC] think() received observation: {observation[:60]}...")
        # Here we simply return the raw observation; actual thinking handled in decide.
        return ThoughtProcess(reasoning_steps=[], final_answer=observation)

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[ReActReasonerLC] Starting decide()")

        executor: AgentExecutor = self._ensure_chain(ctx)
        context_txt = "\n".join(ctx.get("context_snips", []))
        logger.debug(f"[ReActReasonerLC] Context snippet length: {len(context_txt)}")

        payload = {
            "input": thought.final_answer or "",
            "context": context_txt
        }
        logger.debug(f"[ReActReasonerLC] Payload: {payload}")

        result = executor.invoke(payload)
        logger.info("[ReActReasonerLC] AgentExecutor invocation completed.")
        logger.debug(f"[ReActReasonerLC] Result: {result}")

        return {"type": "react", "content": result}

# ========== VerifyReasonerLC ==========
class VerifyReasonerLC(_LCMixin):
    """
    New Verify Reasoner that generates multiple candidate answers,
    then selects the most common (simulating verification).
    """

    def __init__(self, n_attempts: int = 3):
        self.n_attempts = n_attempts
        super().__init__()
        logger.info(f"[VerifyReasonerLC] Initialized with n_attempts={n_attempts}")

    def _build_chain(self, llm: BaseLanguageModel):
        logger.info("[VerifyReasonerLC] Building chain with verify prompt.")
        verify_prompt = PromptTemplate.from_template(
            "Solve step by step and verify each step carefully before final answer. End your answer with 'Final Answer: ...'.\n\nQuestion: {question}\nAnswer:"
        )
        chain = verify_prompt | llm
        logger.debug(f"[VerifyReasonerLC] Prompt input variables: {getattr(verify_prompt, 'input_variables', [])}")
        return chain

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[VerifyReasonerLC] Starting think() for observation: {observation[:60]}...")

        chain = self._ensure_chain(ctx)
        payload = {"question": observation}
        logger.debug(f"[VerifyReasonerLC] Payload: {payload}")

        candidates = []

        for i in range(self.n_attempts):
            out = chain.invoke(payload)
            if hasattr(out, "content"):
                content = extract_content(out).strip()
            else:
                content = str(out).strip()

            candidates.append(content)
            logger.debug(f"[VerifyReasonerLC] Attempt {i+1}: Candidate length: {len(content)}")

        counter = Counter(candidates)
        most_common, count = counter.most_common(1)[0]

        logger.info(f"[VerifyReasonerLC] Generated {len(candidates)} candidates.")
        logger.debug(f"[VerifyReasonerLC] All candidates: {candidates}")
        logger.info(f"[VerifyReasonerLC] Selected final answer: '{most_common[:60]}...' (votes: {count})")

        # Strict parsing using 'Final Answer:'
        final_marker = "Final Answer:"
        if final_marker in most_common:
            parts = most_common.split(final_marker)
            reasoning_text = parts[0].strip()
            final_answer = parts[1].strip()
            reasoning_steps = [step.strip() for step in reasoning_text.split("\n") if step.strip()]
        else:
            final_answer = most_common
            reasoning_steps = most_common.split("\n") if most_common else []

        tp = ThoughtProcess(reasoning_steps=reasoning_steps, final_answer=final_answer)

        logger.info("[VerifyReasonerLC] Think step completed. Returning ThoughtProcess.")
        return tp

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[VerifyReasonerLC] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[VerifyReasonerLC] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[VerifyReasonerLC] Decision constructed and returned without schema.")
        return decision

# ========== SelfConsistencyReasonerLC ==========
class SelfConsistencyReasonerLC(_LCMixin):
    def __init__(self, n_generations: int = 6, prompt: Optional[PromptTemplate] = None):
        self.n_generations = n_generations
        self.prompt = prompt or DEFAULT_COT_PROMPT
        super().__init__()
        logger.info(f"[SelfConsistencyReasonerLC] Initialized with n_generations={n_generations}")

    def _build_chain(self, llm: BaseLanguageModel):
        logger.info("[SelfConsistencyReasonerLC] Building chain with provided or default CoT prompt.")
        chain = self.prompt | llm
        logger.debug(f"[SelfConsistencyReasonerLC] Prompt input variables: {getattr(self.prompt, 'input_variables', [])}")
        return chain

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[SelfConsistencyReasonerLC] Starting think() for observation: {observation[:60]}...")

        chain = self._ensure_chain(ctx)

        context_txt = "\n".join(ctx.get("context_snips", []))
        payload = {"question": observation, "context": context_txt}
        logger.debug(f"[SelfConsistencyReasonerLC] Payload: {payload}")

        generations = []

        for i in range(self.n_generations):
            out = chain.invoke(payload)
            if hasattr(out, "content"):
                content = extract_content(out).strip()
            else:
                content = str(out).strip()

            generations.append(content)
            logger.debug(f"[SelfConsistencyReasonerLC] Generation {i+1}: Output length: {len(content)}")

        counter = Counter(generations)
        most_common, count = counter.most_common(1)[0]

        logger.info(f"[SelfConsistencyReasonerLC] Generated {len(generations)} candidates.")
        logger.debug(f"[SelfConsistencyReasonerLC] All candidates: {generations}")
        logger.info(f"[SelfConsistencyReasonerLC] Selected final answer: '{most_common[:60]}...' (votes: {count})")

        # Strict parsing using 'Final Answer:'
        final_marker = "Final Answer:"
        if final_marker in most_common:
            parts = most_common.split(final_marker)
            reasoning_text = parts[0].strip()
            final_answer = parts[1].strip()
            reasoning_steps = [step.strip() for step in reasoning_text.split("\n") if step.strip()]
        else:
            final_answer = most_common
            reasoning_steps = most_common.split("\n") if most_common else []

        tp = ThoughtProcess(reasoning_steps=reasoning_steps, final_answer=final_answer)

        logger.info("[SelfConsistencyReasonerLC] Think step completed. Returning ThoughtProcess.")
        return tp

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[SelfConsistencyReasonerLC] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[SelfConsistencyReasonerLC] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[SelfConsistencyReasonerLC] Decision constructed and returned without schema.")
        return decision

# ========== MultiPromptCompareReasonerLC ==========
class MultiPromptCompareReasonerLC(_LCMixin):
    def __init__(self, prompt_paths: List[Path] = None):
        self.prompt_paths = prompt_paths or PROMPTS_PATHS
        super().__init__()
        logger.info(f"[MultiPromptCompareReasonerLC] Initialized with {len(self.prompt_paths)} prompt paths.")

    def _build_chain(self, llm: BaseLanguageModel):
        logger.info("[MultiPromptCompareReasonerLC] Building MultiPromptChain from prompt files.")

        prompt_infos = []
        for p in self.prompt_paths:
            text = p.read_text()
            prompt_info = {
                "name": p.stem,
                "description": f"Reasoning prompt from {p.name}",
                "prompt_template": text,
            }
            prompt_infos.append(prompt_info)
            logger.debug(f"[MultiPromptCompareReasonerLC] Loaded prompt: {p.name}, length: {len(text)}")

        chain = MultiPromptChain.from_prompts(llm=llm, prompt_infos=prompt_infos)
        logger.info("[MultiPromptCompareReasonerLC] MultiPromptChain constructed successfully.")
        return chain

    def think(self, observation: str, ctx: Dict[str, Any]) -> ThoughtProcess:
        logger.info(f"[MultiPromptCompareReasonerLC] Starting think() for observation: {observation[:60]}...")

        chain = self._ensure_chain(ctx)
        payload = {"input": observation}
        logger.debug(f"[MultiPromptCompareReasonerLC] Payload: {payload}")

        out = chain.invoke(payload)
        if hasattr(out, "content"):
            content = extract_content(out).strip()
        else:
            content = str(out).strip()

        logger.debug(f"[MultiPromptCompareReasonerLC] Raw result content length: {len(content)}")
        logger.info("[MultiPromptCompareReasonerLC] Raw LLM output processed.")

        # Strict parsing using 'Final Answer:'
        final_marker = "Final Answer:"
        if final_marker in content:
            parts = content.split(final_marker)
            reasoning_text = parts[0].strip()
            final_answer = parts[1].strip()
            reasoning_steps = [step.strip() for step in reasoning_text.split("\n") if step.strip()]
        else:
            final_answer = content
            reasoning_steps = content.split("\n") if content else []

        tp = ThoughtProcess(reasoning_steps=reasoning_steps, final_answer=final_answer)

        logger.info("[MultiPromptCompareReasonerLC] Think step completed. Returning ThoughtProcess.")
        return tp

    def decide(
        self,
        thought: ThoughtProcess,
        ctx: Dict[str, Any],
        schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        logger.info("[MultiPromptCompareReasonerLC] Starting decide()")
        final_text = thought.final_answer.strip()
        logger.debug(f"[MultiPromptCompareReasonerLC] Final answer extracted: {final_text[:60]}...")

        if schema:
            decision = thought_convertion(
                schema=schema,
                ctx=ctx,
                final_text=final_text
            )
            return decision

        decision = {
            "type": "message",
            "content": final_text
        }
        logger.info("[MultiPromptCompareReasonerLC] Decision constructed and returned without schema.")
        return decision

# ========== Factory – create by strategy name  ==========
REASONER_FACTORY: Dict[str, type[ReasoningStrategy]] = {
    "cot": CoTReasoner,
    "tot": ToTReasoner,
    "dspy_cot": DSPyCoTReasoner if _DSPY_AVAILABLE else None,
    "dspy_react": DSPyReActReasoner if _DSPY_AVAILABLE else None,
    "dspy_verify": DSPyVerifyReasoner if _DSPY_AVAILABLE else None,
    "dspy_bon": DSPyBestOfNReasoner if _DSPY_AVAILABLE else None,
    "dspy_mcc": DSPyMultiChainCompareReasoner if _DSPY_AVAILABLE else None,
    "cotLC": CoTReasonerLC,
    "totLC": TreeOfThoughtReasonerLC,
    #"reactLC": ReActReasonerLC,
    "verifyLC": VerifyReasonerLC,
    "self_consistencyLC": SelfConsistencyReasonerLC,
    "multi_promptLC": MultiPromptCompareReasonerLC,
}

def build_reasoner(name: str, **kwargs) -> _LCMixin:
    """Factory used by meta_strategy_controller."""
    logger.info(f"[build_reasoner] Requested reasoner: '{name}' with kwargs: {kwargs}")
    if name not in REASONER_FACTORY:
        logger.error(f"[build_reasoner] Unsupported reasoner '{name}'")
        raise ValueError(f"Unsupported reasoner '{name}'")

    cls = REASONER_FACTORY[name]
    logger.debug(f"Resolved reasoner class: {cls}")

    from inspect import signature
    accepted = {
        p.name
        for p in signature(cls.__init__).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name != "self"
    }
    logger.debug(f"[build_reasoner] Accepted init parameters for '{name}': {accepted}")
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    logger.info(f"[build_reasoner] Reasoner '{name}' instance created successfully.")

    return cls(**filtered) # type: ignore

