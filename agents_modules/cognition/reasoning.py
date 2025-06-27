# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import random
import os
import json
from dotenv import load_dotenv
from typing import Dict, Any, List, Optional

# ========== Third-Party Packages ==========
try:
    import dspy
    from dspy import (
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
    _DSPY_AVAILABLE = False

# ========== Internal Application Modules ==========
from agents_modules.cognition.cognition_base import ReasoningStrategy, CognitionModule

# ========== Load environment + set LM ==========
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if _DSPY_AVAILABLE and not dspy.settings.lm:
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in .env")
    dspy.settings.configure(lm=dspy.LM(model="gpt-4o",api_key=api_key))
       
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
    def __init__(self, few_shot_window: int = 5):
        # Few-shot caching
        self.recent_examples: List[str] = []
        self._few_shot_window = few_shot_window
        # Reflection list injected from lifecycle
        self.injected_reflections: List[str] = []

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def gather_context(
        self,
        cognition: CognitionModule,
        observation: str,
        ext_ctx: Optional[Dict[str, Any]] = None,
        k_mem: int = 3,
    ) -> Dict[str, Any]:
        """
        Collect semantic / procedural / scenario memory snippets
        + reflections + recent few-shot examples.
        """
        # 1) memory
        memory_snips: List[str] = []
        if cognition.memory:
            try:
                # >>>>>> semantic <<<<<<
                sem_hits = cognition.memory.retrieve_semantic(observation,
                                                              top_k=k_mem)
                memory_snips.extend(sem_hits)

                # >>>>>> procedural <<<<<<
                proc_hits = cognition.memory.procedure.query(observation, k=2)
                for h in proc_hits:
                    memory_snips.append(f"[PROC] {json.dumps(h, ensure_ascii=False)}")

                # >>>>>> scenario (GraphRAG) <<<<<<
                scen_result = cognition.memory.retrieve_scenario(
                    observation,
                    context="reasoning",
                    top_k=2,
                )
                memory_snips.extend(
                    [f"[SCEN] {c}" for c in scen_result.get("context_chunks", [])[:2]]
                )
            except Exception as e:
                print(f"[Warning] Memory gather_context failed: {e}")
                pass

        reflections = (
            getattr(cognition, "injected_reflections", []) or self.injected_reflections
        )

        return {
            "memory": memory_snips,
            "reflections": reflections,
            "few_shot": self.recent_examples[-self._few_shot_window :],
            "external": ext_ctx or {},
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

    # ------------------------------------------------------------------ #
    #                       abstract methods                       
    # ------------------------------------------------------------------ #
    def think(self, cognition: CognitionModule, observation: str, context: Dict[str, Any]) -> str:
        raise NotImplementedError()

    def decide(self, cognition: CognitionModule, thought: str) -> Dict[str, Any]:
        raise NotImplementedError()

# ===================================================================
#                             CLASS: Handwritten reasoners
# ===================================================================

# ========== CoT ==========
class CoTReasoner(MemoryAwareReasoner):
    def think(self, cognition, observation, context):
        ctx = self.gather_context(cognition, observation, context)
        prefix = self.format_prefix(ctx)
        prompt = (
            f"{prefix}"
            "Think step-by-step and reference the context above if helpful.\n\n"
            f"Observation: {observation}\nThought:"
        )
        return cognition.llm.invoke(prompt).content

    def decide(self, cognition, thought):
        answer = thought.split("Answer:")[-1].strip()
        return {"type": "message", "content": answer}

# ========== ToT_v1 ==========
class ToTReasonerV1(MemoryAwareReasoner):
    """Beam search Tree-of-Thought"""
    def __init__(self, beam: int = 3, depth: int = 3):
        super().__init__()
        self.beam, self.depth = beam, depth

    def _expand(self, cognition, prefix: str, state: str, obs: str) -> List[str]:
        prompt = f"{prefix}{obs}\nCurrent partial: {state}\nContinue thinking (one line):"
        lines = cognition.llm.predict(prompt).split("\n")
        return [ln.strip() for ln in lines if ln.strip()][: self.beam]

    def think(self, cognition, observation, context):
        ctx = self.gather_context(cognition, observation, context)
        prefix = self.format_prefix(ctx)

        frontier: List[tuple[str, float]] = [("", 0.0)]
        for _ in range(self.depth):
            cand_list: List[tuple[str, float]] = []
            for state, _ in frontier:
                for cand in self._expand(cognition, prefix, state, observation):
                    score = random.random()            # 可替换为 value-net
                    cand_list.append((cand, score))
            frontier = sorted(cand_list, key=lambda x: x[1], reverse=True)[: self.beam]
        return frontier[0][0]

    def decide(self, cognition, thought):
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
            api_key = os.getenv("OPENAI_API_KEY")
            dspy.settings.configure(lm=dspy.OpenAI(model="gpt-4o", api_key=api_key))
            
# ========== DSPy-CoT ==========
class DSPyCoTReasoner(DSPyReasonerBase):
    def __init__(self):
        super().__init__()
        self._program = None
        
    def _init(self):
        self._program = ChainOfThought(signature=CoTSignature)
        
    def think(self, 
              cognition, 
              observation, 
              context):
        if self._program is None:
            self._init()
            
        ctx = self.gather_context(cognition, observation, context)    
        question = self.format_prefix(ctx) + observation
        result = self._program(question=question)
        
        return result

    def decide(self, cognition, thought):
        return {"type":"message","content": str(thought)}
    
# ========== DSPy-ReAct ==========    
class DSPyReActReasoner(DSPyReasonerBase):
    def __init__(self, tools: Optional[list] = None):
        super().__init__()
        self.agent = None
        self.tools = tools or []
        
    def _init(self):
        self.agent = ReAct(signature=ReActSignature, 
                           tools=self.tools, 
                           max_iters=5
                           )
        
    def think(self, 
              cognition, 
              observation, 
              context):
        if self.agent is None:
            self._init()
        ctx = self.gather_context(cognition, 
                                  observation, 
                                  context)    
        
        prompt = self.format_prefix(ctx) + observation
        output = self.agent(question=prompt)
        return output.answer if hasattr(output, "answer") else str(output)

    def decide(self, cognition, thought):
        return {"type": "react", "content": thought}
    
# ========== DSPy-CoV ==========    
class DSPyVerifyReasoner(DSPyReasonerBase):
    def __init__(self):
        super().__init__()
        self.solve = None
    def _init(self): 
        self.solve = Predict(VerifySignature)

    def think(self, cognition, observation, context):
        if self.solve is None: self._init()
        ctx = self.gather_context(cognition, observation, context)    
        question = self.format_prefix(ctx) + observation
        res = self.solve(question=question)
        return f"{res.rationale} ⇒ {res.answer}"

    def decide(self, cognition, thought):
        return {"type": "message", "content": thought.split("⇒")[-1].strip()}

# ========== DSPy-Best-of-N Reasoner ==========
class DSPyBestOfNReasoner(MemoryAwareReasoner):
    def __init__(self, k=5, threshold=0.0):
        super().__init__()
        self.best = None
        self.k = k
        self.threshold = threshold
        
    def _init(self):
        base = ChainOfThought(signature=CoTSignature)
        
        def reward_fn(example, pred) -> float:
            return 1.0 if pred.answer.strip() else 0.0  
        
        self.best = BestOfN(module=base, 
                            N=self.k,
                            reward_fn=reward_fn,
                            threshold=self.threshold
                            )
        
    def think(self, cognition, observation, context):
        if self.best is None: self._init()
        prompt = self.format_prefix(self.gather_context(cognition, observation)) + observation
        return self.best(question=prompt).answer

    def decide(self, cognition, thought):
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
  
    def think(self, cognition, observation, context):
        if self.compare is None: 
            self._init()
        prompt = self.format_prefix(self.gather_context(cognition, observation, context)) + observation
        completions = [self.generator(question=prompt) for _ in range(self.n)]
        result = self.compare(question=prompt, completions=completions)
        return result.answer
    
    def decide(self, cognition, thought):
        return {"type":"message","content":thought}
    
# ========== __all__ ==========
__all__ = [
    "MemoryAwareReasoner",
    "CoTReasoner",
    "ToTReasonerV1",
    "DSPyCoTReasoner",
    "DSPyReActReasoner",
    "DSPyVerifyReasoner",
    "DSPyBestOfNReasoner",
    "DSPyMultiChainCompareReasoner"
]
