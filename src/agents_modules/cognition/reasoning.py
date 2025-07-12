# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import random
import logging
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, Any, List, Optional
from pathlib import Path

# ========== Third-Party Packages ==========
from langchain.base_language import BaseLanguageModel
from langchain.prompts import PromptTemplate
from langchain.chains import (
    LLMChain,
    LLMCheckerChain,
    MultiPromptChain,
)
from langchain.agents import AgentExecutor, create_react_agent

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
from config import ENV, DEFAULT_COT_PROMPT, PROMPTS_PATHS

# ===================================================================
#                             Environment & default constants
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
def extract_content(out: Any) -> str:
    return out.content if hasattr(out, "content") else str(out)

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

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def gather_context(
        self,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        memory_snips: List[str] = ctx.get("context_snips", [])

        reflections = self.injected_reflections

        return {
            "memory": memory_snips,
            "reflections": reflections,
            "few_shot": self.recent_examples[-self._few_shot_window :],
            "external": ctx.get("external", {}),
        }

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

        return "\n\n".join(sections) + ("\n\n" if sections else "")

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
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
    def think(self, observation: str, ctx: Dict[str, Any]) -> str:
        cpack = self.gather_context(ctx)
        prefix = self.format_prefix(cpack)
        prompt = (
            f"{prefix}"
            "Think step-by-step and reference the context above if helpful.\n\n"
            f"Observation: {observation}\nThought:"
        )
        return ctx["llm"].invoke(prompt).content

    def decide(self, thought: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        answer = thought.split("Answer:")[-1].strip()
        return {
            "type": "message",
            "content": answer
        }

# ========== ToT ==========
class ToTReasoner(MemoryAwareReasoner):
    def __init__(
            self,
            beam: int = 3,
            depth: int = 3
    ):
        super().__init__()
        self.beam = beam
        self.depth = depth

    def _expand(
            self,
            prefix: str,
            state: str,
            obs: str,
            ctx: Dict[str, Any]
    ) -> List[str]:
        prompt = f"{prefix}{obs}\nCurrent partial: {state}\nContinue thinking (one line):"
        lines = extract_content(ctx["llm"].invoke(prompt)).split("\n")
        return [ln.strip() for ln in lines if ln.strip()][: self.beam]

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
        cpack = self.gather_context(ctx)
        prefix = self.format_prefix(cpack)

        frontier: List[tuple[str, float]] = [("", 0.0)]
        for _ in range(self.depth):
            cand_list: List[tuple[str, float]] = []
            for state, _ in frontier:
                for cand in self._expand(prefix, state, observation, ctx):
                    score = random.random()
                    cand_list.append((cand, score))
            frontier = sorted(cand_list, key=lambda x: x[1], reverse=True)[: self.beam]
        return frontier[0][0] if frontier else ""

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type": "message", "content": thought}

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

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
        question = self.format_prefix(self.gather_context(ctx)) + observation
        res = self.program(question=question)
        return f"{res.rationale}\nAnswer: {res.answer}"

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type": "message", "content": thought.split("Answer:")[-1].strip()}
    
# ========== DSPy-ReAct ==========    
class DSPyReActReasoner(DSPyReasonerBase):
    def __init__(self, tools: Optional[list] = None):
        super().__init__()
        self.agent = ReAct(
            signature=ReActSignature,
            tools=tools or [],
            max_iters=5
        )

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
        question = self.format_prefix(self.gather_context(ctx)) + observation
        res = self.agent(question=question)
        return res.answer if hasattr(res, "answer") else str(res)

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type": "react", "content": thought}
    
# ========== DSPy-CoV ==========    
class DSPyVerifyReasoner(DSPyReasonerBase):
    def __init__(self):
        super().__init__()
        self.solve = Predict(VerifySignature)

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
        question = self.format_prefix(self.gather_context(ctx)) + observation
        res = self.solve(question=question)
        return f"{res.rationale}\nAnswer: {res.answer}"

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type": "message", "content": thought.split("Answer:")[-1].strip()}

# ========== DSPy-Best-of-N Reasoner ==========
class DSPyBestOfNReasoner(MemoryAwareReasoner):
    def __init__(
            self,
            k=5,
            threshold=0.0
    ):
        super().__init__()
        self.best = None
        self.k = k
        self.threshold = threshold
        
    def _init(self):
        base = ChainOfThought(signature=CoTSignature)
        
        def reward_fn(example, pred) -> float:
            return 1.0 if pred.answer.strip() else 0.0  
        
        self.best = BestOfN(
            module=base,
            N=self.k,
            reward_fn=reward_fn,
            threshold=self.threshold
        )
        
    def think(self, observation: str, ctx: Dict[str, Any]) -> str:
        if self.best is None: self._init()
        prompt = self.format_prefix(self.gather_context(ctx)) + observation
        return self.best(question=prompt).answer

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type": "message", "content": thought}
   
# ========== DSPy-MultiChainComparison ==========
class DSPyMultiChainCompareReasoner(DSPyReasonerBase):
    def __init__(self, n_chains=3):
        super().__init__()
        self.n=n_chains
        self.compare: MultiChainComparison | None = None
        self.generator = None
        
    def _init(self):
        self.compare = MultiChainComparison(signature=MultiChainCompareSignature)
        self.generator = ChainOfThought(signature=MultiChainCompareSignature)
  
    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
        if self.compare is None: 
            self._init()
        prompt = self.format_prefix(self.gather_context(ctx)) + observation
        completions = [self.generator(question=prompt) for _ in range(self.n)]
        result = self.compare(question=prompt, completions=completions)
        return result.answer
    
    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type":"message","content":thought}

# ===================================================================
# Lang-based reasoners
# ===================================================================
class _LCMixin(ReasoningStrategy):
    """Mixin that lazily initialises its LangChain object using the ctx['llm'] single‑ton.

    Subclasses must implement `_build_chain(llm)` returning a LangChain **runnable**
    exposing `.invoke()` or `.run()`.
    """

    _chain = None  # cached per‑instance

    def _ensure_chain(
            self,
            ctx: Dict[str, Any]
    ):
        if self._chain is None:
            llm: BaseLanguageModel = ctx["llm"]
            self._chain = self._build_chain(llm)
        return self._chain

    # ---- ReasoningStrategy API wrappers ---- #
    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:  # noqa: D401 – simple
        chain = self._ensure_chain(ctx)
        ctx_text = "\n".join(ctx.get("context_snips", []))
        # Build payload dynamically based on prompt variables
        ivars: set[str] = set()
        if hasattr(chain, "prompt") and hasattr(chain.prompt, "input_variables"):
            ivars = set(chain.prompt.input_variables)

        payload: Dict[str, Any] = {}
        if "question" in ivars:
            payload["question"] = observation
        elif "input" in ivars:
            payload["input"] = observation
        elif ivars:
            payload[next(iter(ivars))] = observation  # fallback first var

        if "context" in ivars:
            payload["context"] = ctx_text
        elif "memory" in ivars:
            payload["memory"] = ctx_text

        # run / invoke handling
        if hasattr(chain, "run"):
            return chain.run(**payload)
        return chain.invoke(payload)

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Default decide simply returns the thought as answer‑action.
        Override for specialised agents (ReAct).
        """
        return {"type": "answer", "content": thought}

    # ---- subclass hook ---- #
    def _build_chain(
            self,
            llm: BaseLanguageModel
    ):  # noqa: D401 – abstract mixin
        raise NotImplementedError

# ========== CoTReasonerLC ==========
class CoTReasonerLC(_LCMixin):
    """One-shot Chain-of-Thought."""

    def __init__(self, prompt: Optional[PromptTemplate] = None):
        self.prompt = prompt or DEFAULT_COT_PROMPT
        super().__init__()

    def _build_chain(
            self,
            llm: BaseLanguageModel
    ):
        return self.prompt | llm

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:
        chain = self._ensure_chain(ctx)
        payload = {"context": ctx, "question": observation}

        return chain.invoke(payload)

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"type": "answer", "content": thought}

# ========== TreeOfThoughtReasonerLC ==========
class TreeOfThoughtReasonerLC(_LCMixin):
    """Beam/DFS Tree-of-Thought search; impl via ToTChain."""
    def __init__(self, k_rounds: int = 5):
        self.k_rounds = k_rounds
        super().__init__()

    def _build_chain(self, llm: BaseLanguageModel):
        prompt = PromptTemplate.from_template(
            "You are a helpful reasoning agent. Solve this step by step: {question}"
        )
        return prompt | llm

    def think(self, observation: str, ctx: Dict[str, Any]) -> str:
        chain = self._ensure_chain(ctx)

        payload = {"question": observation}

        # Generate k_rounds candidates
        generations = []
        for _ in range(self.k_rounds):
            if hasattr(chain, "run"):
                out = chain.run(**payload)
            else:
                out = chain.invoke(payload)
            generations.append(extract_content(out).strip())

        # Simple majority vote
        most_common, count = Counter(generations).most_common(1)[0]
        print(f"[ToTRebuilt] Candidates: {generations}")
        print(f"[ToTRebuilt] Selected: {most_common} (votes: {count})")

        return most_common

    def decide(self, thought: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "answer", "content": thought}

# ========== ReActReasonerLC ==========
class ReActReasonerLC(_LCMixin):
    def __init__(self, tools: Optional[List[Any]] = None):
        self.tools = tools or []
        super().__init__()

    def _build_chain(self, llm: BaseLanguageModel):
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
        return AgentExecutor(agent=agent, tools=self.tools, verbose=False)

    def think(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> str:  # type: ignore[override]
        return observation

    def decide(
            self,
            thought: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:  # type: ignore[override]
        executor: AgentExecutor = self._ensure_chain(ctx)
        context_txt = "\n".join(ctx.get("context_snips", []))
        return executor.invoke({"input": thought or "", "context": context_txt})

# ========== VerifyReasonerLC ==========
class VerifyReasonerLC(_LCMixin):
    """
    New Verify Reasoner that generates multiple candidate answers,
    then selects the most common (simulating verification).
    """

    def __init__(self, n_attempts: int = 3):
        self.n_attempts = n_attempts
        super().__init__()

    def _build_chain(self, llm: BaseLanguageModel):
        verify_prompt = PromptTemplate.from_template(
            "Solve step by step and verify each step carefully before final answer:\n\nQuestion: {question}\nAnswer:"
        )
        return verify_prompt | llm

    def think(self, observation: str, ctx: Dict[str, Any]) -> str:
        chain = self._ensure_chain(ctx)
        payload = {"question": observation}

        candidates = []
        for _ in range(self.n_attempts):
            out = chain.invoke(payload)
            if hasattr(out, "content"):
                candidates.append(extract_content(out).strip())
            else:
                candidates.append(out.strip())

        most_common, count = Counter(candidates).most_common(1)[0]
        print(f"[VerifyLC] Candidates: {candidates}")
        print(f"[VerifyLC] Selected: {most_common} (votes: {count})")

        return most_common

    def decide(self, thought: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "answer", "content": thought}

# ========== SelfConsistencyReasonerLC ==========
class SelfConsistencyReasonerLC(_LCMixin):
    def __init__(self, n_generations: int = 6, prompt: Optional[PromptTemplate] = None):
        self.n_generations = n_generations
        self.prompt = prompt or DEFAULT_COT_PROMPT
        super().__init__()

    def _build_chain(self, llm: BaseLanguageModel):
        return self.prompt | llm

    def think(self, observation: str, ctx: Dict[str, Any]) -> str:
        chain = self._ensure_chain(ctx)

        context_txt = "\n".join(ctx.get("context_snips", []))
        payload = {"question": observation, "context": context_txt}

        generations = []
        for _ in range(self.n_generations):
            out = chain.invoke(payload)
            if hasattr(out, "content"):
                generations.append(extract_content(out).strip())
            else:
                generations.append(out.strip())

        most_common, count = Counter(generations).most_common(1)[0]
        print(f"[SelfConsistencyLC] Candidates: {generations}")
        print(f"[SelfConsistencyLC] Selected: {most_common} (votes: {count})")

        return most_common

    def decide(self, thought: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "answer", "content": thought}

# ========== MultiPromptCompareReasonerLC ==========
class MultiPromptCompareReasonerLC(_LCMixin):
    def __init__(self, prompt_paths: List[Path]=None):
        self.prompt_paths = prompt_paths or PROMPTS_PATHS
        super().__init__()

    def _build_chain(self, llm: BaseLanguageModel):
        prompt_infos = []
        for p in self.prompt_paths:
            prompt_infos.append(
                {
                    "name": p.stem,
                    "description": f"Reasoning prompt from {p.name}",
                    "prompt_template": p.read_text(),
                }
            )
        return MultiPromptChain.from_prompts(llm=llm, prompt_infos=prompt_infos)

    def think(self, observation: str, ctx: Dict[str, Any]) -> str:
        chain = self._ensure_chain(ctx)

        payload = {"input": observation}

        return chain.invoke(payload)

    def decide(self, thought: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "answer", "content": thought}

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
    "reactLC": ReActReasonerLC,
    "verifyLC": VerifyReasonerLC,
    "self_consistencyLC": SelfConsistencyReasonerLC,
    "multi_promptLC": MultiPromptCompareReasonerLC,
}

def build_reasoner(name: str, **kwargs) -> _LCMixin:
    """Factory used by meta_strategy_controller."""
    if name not in REASONER_FACTORY:
        raise ValueError(f"Unsupported reasoner '{name}'")

    cls = REASONER_FACTORY[name]
    from inspect import signature
    accepted = {
        p.name
        for p in signature(cls.__init__).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name != "self"
    }
    filtered = {k: v for k, v in kwargs.items() if k in accepted}

    return cls(**filtered) # type: ignore

