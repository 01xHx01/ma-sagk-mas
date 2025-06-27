# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import json
import time
import threading
import tkinter as tk
from dotenv import load_dotenv

# ========== Third-Party Packages ==========
import instructor
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field, create_model
from instructor import patch
from openai import OpenAI
from langgraph.graph import END, START, StateGraph

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             Environment & default constants
# ===================================================================
SCHEMA_PATH = "perception_schema_config.json"

# Loading environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Langfuse setup
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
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
    def __init__(
            self,
            name: str = "perception",
            model_name: str = "gpt-4o",
            temperature: float = 0.2,
            schema_config_path: str = SCHEMA_PATH,
            launch_gui: bool = True,
            agent=None
    ):
        self.name = name
        self.model_name = model_name
        self.temperature = temperature
        self.agent = agent

        # OpenAI + Instructor client
        self.client = instructor.patch(OpenAI(api_key=OPENAI_API_KEY))

        # Support dynamic schema loading (JSON format)
        self.schema_config = self._load_schema_config(schema_config_path)
        self.graph = self._build_graph()

        # GUI
        if launch_gui:
            threading.Thread(target=self._launch_gui, daemon=True).start()

    @staticmethod
    def _load_schema_config(
            path: Optional[str]
    ) -> Dict[str, BaseModel]:
        if not path or not os.path.exists(path):
            return {}

        with open(path, "r") as f:
            raw_config = json.load(f)

        schemas = {}
        for name, entry in raw_config["schema_config"].items():
            field_defs = entry["fields"]
            annotations = {
                fname: (
                    eval(fdef["type"]),
                    Field(..., description=fdef.get("desc", ""))
                )
                for fname, fdef in field_defs.items()
            }
            model = create_model(name.capitalize() + "Schema", **annotations)
            schemas[name] = {"model": model, "fields": field_defs}

        return schemas

    @staticmethod
    def _map_to_memory_item(
            parsed: dict,
            field_map: dict,
            category: str,
            agent_id: str = "agent_default"
    ) -> MemoryItem:
        mapped = {
            "task_id": "task_unknown",
            "agent_id": agent_id,
            "type": category,
            "content": "",
            "meta": {},
            "args": {},
            "tool": None,
            "result": None,
            "ts": time.time(),
        }

        for key, val in parsed.items():
            mapping = field_map.get(key, {}).get("map_to", f"meta.{key}")
            parts = mapping.split(".")
            if parts[0] == "meta":
                mapped["meta"][parts[1]] = val
            else:
                mapped[parts[0]] = val

            # importance override
            field_def = field_map.get(key)
            print(json.dumps(field_def, indent=2))
            if isinstance(field_def, dict) and "importance" in field_def:
                mapped["meta"]["importance"] = field_def["importance"]
                print(field_def["importance"])

        return MemoryItem(**mapped)

    def _launch_gui(self):
        if getattr(self, "_gui_launched", False):
            return
        from .perception_gui import PerceptionGUI
        root = tk.Tk()
        gui = PerceptionGUI(self,root)
        gui.percept = lambda input_data: self.__call__(input_data)
        gui.run_agent_callback = self._run_agent_from_gui
        root.mainloop()

    def _run_agent_from_gui(self, input_text: str):
        if not self.agent:
            print("[PerceptionModule] No agent graph attached.")
            return {"error": "No agent graph"}
        input_data = {"input": input_text}
        return self.agent.invoke(input_data)

    def _build_graph(self):
        builder = StateGraph(dict)
        
        # LLM routers and processors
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
            schema_obj = self.schema_config.get(
                cat, {"model": DefaultSchema,
                      "fields": {}}
            )
            schema_model = schema_obj["model"]
            field_map = schema_obj["fields"]

            def make_processor(
                    schema_model=schema_model,
                    field_map=field_map,
                    schema = cat,
            ):
                def processor(
                        state: Dict[str, Any]
                ) -> Dict[str, Any]:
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
                    memory_item = self._map_to_memory_item(
                        result.model_dump(),
                        field_map,
                        schema
                    )
                    return {"processed": memory_item}
                return processor

            builder.add_node(cat, make_processor())
        
        # Setting the entry point
        builder.set_entry_point("router")
        
        # Merge nodes
        def merger(state: Dict[str, Any]) -> Dict[str, Any]:
            processed = state.get("processed")
            return {"events": [processed] if processed else []}
        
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

    def __call__(
            self,
            raw_input: str | Dict[str, Any],
            agent=None
    ) -> Dict[str, Any]:
        if isinstance(raw_input, str):
            state = {"input": raw_input}
        else:
            state = raw_input

        result = self.graph.invoke(state)
        if agent and "events" in result:
            for event in result["events"]:
                event.task_id = getattr(agent, "task_id", "unknown_task")
                if hasattr(agent, "memory"):
                    agent.memory.write_event(event)
        return self.graph.invoke(state)
