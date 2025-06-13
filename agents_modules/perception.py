import os
import json
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field, create_model
from instructor import from_openai, patch
from openai import OpenAI
from langgraph.graph import END, START, StateGraph
from langchain_community.chat_models import ChatOpenAI
from langfuse.callback import CallbackHandler
from langfuse.decorators import observe
from dotenv import load_dotenv

# ========== Initial Setup ==========
# Loading environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Langfuse setup
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

class InputType(BaseModel):
    category: Literal[
        "self_state", "env_change", "agent_msg",
        "user_input", "ext_knowledge", "feedback"
    ]

class DefaultSchema(BaseModel):
    summary: str = Field(..., description="Semantically compressed summary")
    key_entities: list[str] = Field(default_factory=list, description="Key Entities")
    source: str = Field(..., description="Information source identification")

# ========== Perception Module Class ==========
class PerceptionModule:
    def __init__(self, name: str = "perception",
                 model_name: str = "gpt-4o",
                 temperature: float = 0.2,
                 schema_config_path: Optional[str] = None):
        self.name = name
        self.model_name = model_name
        self.temperature = temperature

        # OpenAI + Instructor client
        self.client = from_openai(OpenAI(api_key=OPENAI_API_KEY))

        # Support dynamic schema loading (json format)
        self.schema_config = self._load_schema_config(schema_config_path)
        self.graph = self._build_graph()
        
    def _load_schema_config(self, path: Optional[str]) -> Dict[str, BaseModel]:
        if not path or not os.path.exists(path):
            return {}

        with open(path, "r") as f:
            raw_config = json.load(f)

        schemas = {}
        for name, fields in raw_config["schema_config"].items():
            annotations = {k: (eval(v["type"]), Field(..., description=v["desc"]))
                           for k, v in fields.items()}
            model = create_model(name, **annotations)
            schemas[name] = model
        return schemas
    
    def _build_graph(self):
        builder = StateGraph(dict)
        
        # LLM routers and processors
        @observe(name="router")
        def router(state: Dict[str, Any]) -> Dict[str, Any]:
            raw_input = state.get("input", "")
            prompt = (
                "Please determine which type of perception input the following input belongs to:\n"
                "(self_state, env_change, agent_msg, user_input, ext_knowledge, feedback):\n" + str(raw_input)
            )
            result = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                response_model=InputType
            )
            return {"category": result.category, "input": raw_input}

        builder.add_node("router", router)
        
        ## Processors for each type of perception input
        categories = [
            "user_input", "self_state", "env_change",
            "agent_msg", "ext_knowledge", "feedback"
        ]        
        for cat in categories:
            schema_cls = self.schema_config.get(cat, DefaultSchema)
            
            @observe(name=f"process_{cat}")
            def make_processor(schema=cat, schema_model=schema_cls):
                def processor(state: Dict[str, Any]) -> Dict[str, Any]:
                    raw = state.get("input", "")
                    prompt = (
                        f"You are the perception module of the agent. "
                        f"Please summarize the following input into structured type `{schema}`:\n" + str(raw)
                    )
                    result = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        response_model=schema_model
                    )
                    return {"processed": result.model_dump()}
                return processor

            builder.add_node(cat, make_processor())
        
        # Setting the entry point
        builder.set_entry_point("router")
        
        # Merge nodes
        def merger(state: Dict[str, Any]) -> Dict[str, Any]:
            return {"events": state.get("processed", [])}
        
        builder.add_node("merger", merger)

        # Add conditional edges
        def route_category(state: Dict[str, Any]) -> str:
            return state.get("category", "user_input")
        
        builder.add_conditional_edges(
            "router",
            route_category,
            {cat: cat for cat in categories}
        )
        
        # Add edges to merge nodes
        for cat in categories:
            builder.add_edge(cat, "merger")
            
        # Set the end point    
        builder.set_finish_point("merger")
        
        return builder.compile()

    def __call__(self, raw_input: str | Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(raw_input, str):
            state = {"input": raw_input}
        else:
            state = raw_input
        return self.graph.invoke(state)
# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----  