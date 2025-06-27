class WorldModel:
    """Simple example: only store the latest result in the state, which can be expanded to add causal inference/prediction."""
    def __init__(self): self.state = {}
    def update(self, result):
        self.state["last_result"] = result
        return self.state
# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----  