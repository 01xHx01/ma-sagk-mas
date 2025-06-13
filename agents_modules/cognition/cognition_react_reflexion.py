from cognition_base import CognitionModule
from memory import MemoryModule
from world_model import WorldModel
from action_system import ActionSystem
from cognition_utils.reflection_pool import SemanticRetriever, ReflectionPool
from cognition_utils.learning import MultiTierLearning
from cognition_utils.reasoning import ReActReflexReasoner, ToTReasoner
from cognition_utils.planning import GraphPlanner
from cognition_utils.lifecycle import ReflectiveLifecycle
from cognition_utils.meta_strategy_controller import MetaStrategyController

# LLM
from langchain.chat_models import ChatOpenAI

# ========== ReActReflexion Cognition Module Class ==========
class ReactReflexionModule(CognitionModule):
    """ReAct + Reflexion + ToT + LangGraph Planner + three-layer memory"""

    def __init__(self,
        model_name:str="gpt-4o-mini",
        temperature:float=0.2,
        **kwargs):

        llm      = ChatOpenAI(model_name=model_name, temperature=temperature)
        memory   = MemoryModule()
        retriever= SemanticRetriever()
        reflections = ReflectionPool()

        reasoners = {
            "react_reflex": ReActReflexReasoner(llm, reflections),
            "tot":          ToTReasoner(llm, beam_size=3, depth=3)
        }
        meta = MetaStrategyController(list(reasoners))

        super().__init__(
            reasoner   = reasoners["react_reflex"],
            learning   = MultiTierLearning(memory, reflections),
            planner    = GraphPlanner(llm),
            lifecycle  = ReflectiveLifecycle(max_retries=1),
            perception_module = None,
            memory_module     = memory,
            world_model       = WorldModel(),
            action_system     = ActionSystem(),
            llm               = llm,
            **kwargs
        )

        # Additional Properties
        self.reasoners = reasoners
        self.meta_strategy = meta
        self.reflection_pool = reflections
        self.semantic_retriever = retriever   # If you need to share across agents, you can inject it externally

# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----  