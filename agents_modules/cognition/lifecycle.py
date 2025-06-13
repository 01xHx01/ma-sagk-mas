from __future__ import annotations
from cognition_base import LifecycleManager, CognitionModule
from typing import Dict, Any, List

class ReActReflexionLifecycle(LifecycleManager):
    """
    Lifecycle:
        1. Perceive observation
        2. Retrieve relevant STM/LTM snippets  
        3. Reason (multi-strategy via meta-controller)
        4. Persist thought into STM           
        5. Act
        6. If failed: reflect (action level), retry with new strategy
        7. If still failed: reflect (strategy level)
    """

    def __init__(self, max_retries: int = 1):
        self.max_retries = max_retries
        
    def _inject_memory(self, cognition, obs: str, k: int = 3) -> List[str]:
        """Retrieve memory fragments (semantic/episodic) related to obs."""
        if cognition.memory:
            try:
                return cognition.memory.retrieve(obs, k)
            except Exception:
                return []
        return []
    
    def run_cycle(
        self,
        cognition: "CognitionModule",
        raw_input: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        context = context or {}
        obs = cognition.perceive(raw_input)

    # ------------------------------------------------------------------ #
    #                       Main Loop                       
    # ------------------------------------------------------------------ #
        for attempt in range(self.max_retries + 1):
            
            # Memory injection
            memory_snippets = self._inject_memory(cognition, obs, k=3)
            ctx_with_mem = {**context, "memory": memory_snippets}        
            
            # think
            thought = cognition.reasoner.think(cognition, obs, ctx_with_mem)
            
            # Write Thought to STM
            if cognition.memory:
                cognition.memory.write_event(
                    {
                        "type": "thought",
                        "observation": obs,
                        "content": thought,
                        "attempt": attempt,
                    }
                )      
                
            # Action & Feedback    
            action  = cognition.reasoner.decide(cognition, thought)
            action  = cognition.validate(action)
            result  = cognition.dispatch_action(action)
            cognition.observe_result(result)
            cognition.update_state(obs, thought, action, result)

            # learning
            cognition.learning.short_term(cognition, thought, action, result)

            # success
            if "error" not in result:
                cognition.learning.long_term(cognition)
                
                if hasattr(cognition, "meta_strategy"):
                    cognition.meta_strategy.update(cognition.current_reasoner_name, True) 
                    
                return {
                    "observation": obs,
                    "thought": thought,
                    "action": action,
                    "result": result,
                    "reflection": None if attempt == 0 else "success after reflection",
                    "memory_used": memory_snippets,
                }

            # reflection
            reflection = f"Action `{action}` failed because {result.get('error', 'unknown')}."
            ref_item = {
                "level": "action",
                "content": reflection,
                "meta":  {"obs": obs, "attempt": attempt},
            }
            # Writing to Memory & ReflectionPool
            if cognition.memory:
                cognition.memory.write_event({"reflection": ref_item})
            if getattr(cognition, "reflection_pool", None):
                cognition.reflection_pool.add(**ref_item)
                
            if hasattr(cognition, "meta_strategy"):
                cognition.meta_strategy.update(
                    cognition.current_reasoner_name, success=False
                )
            # Update strategy score
            cognition.meta_strategy.update(cognition.current_strategy, success=False)

            # The next loop will use the new reasoner selected by meta-strategy
            cognition.switch_reasoner()

        # All attempts failed
        return {
            "observation": obs,
            "result": {"error": "all attempts failed"},
            "reflection": "max retries reached",
        }    
# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----      