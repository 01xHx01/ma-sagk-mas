# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import json
import time
import threading
import tkinter as tk
from enum import Enum

# ========== Third-Party Packages ==========
import instructor
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field, create_model
from instructor import patch
from openai import OpenAI
from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import MemoryItem
from config import ENV, PERCEPTION__DEFAULT_CFG

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
CategoryEnum = Enum(
    "CategoryEnum",
    {c.upper(): c for c in PERCEPTION__DEFAULT_CFG["categories"]}
)

class InputType(BaseModel):
    category: CategoryEnum

class DefaultSchema(BaseModel):
    summary: str = Field(..., description="Semantically compressed summary, as main content.")
    source: str = Field(..., description="Information source identification (e.g., user, tool, system).")
    priority: Optional[str] = Field("Medium", description="Task priority level: High, Medium, or Low.")
    intent: Optional[str] = Field(None, description="Optional intent or purpose, if available.")
    entities: Optional[list[str]] = Field(default_factory=list, description="Related entities or targets.")

# ========== Perception Module Class ==========
class PerceptionModule:
    def __init__(
            self,
            name: str = "perception",
            model_name: str = PERCEPTION__DEFAULT_CFG["model_name"],
            temperature: float = PERCEPTION__DEFAULT_CFG["temperature"],
            schema_config_path: str = PERCEPTION__DEFAULT_CFG["schema_config_path"],
            launch_gui: bool = True,
            agent=None,
    ):
        self.name = name
        self.model_name = model_name
        self.temperature = temperature
        self.agent = agent

        # OpenAI + Instructor client
        self.client = instructor.patch(OpenAI(api_key=ENV["OPENAI_API_KEY"]))

        # Support dynamic schema loading (JSON format)
        self.schema_config = self._load_schema_config(schema_config_path)
        self.graph = self._build_graph()

        # GUI
        if launch_gui:
            if threading.current_thread() is threading.main_thread():
                self._launch_gui()
            else:
                print("[PerceptionModule][Warning] GUI not started: "
                      "must be launched from main thread.")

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

    # ------------------------------------------------------------------ #
    #                       Input Process
    # ------------------------------------------------------------------ #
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

        return MemoryItem(**mapped)

    def _build_graph(self):
        builder = StateGraph(dict)
        
        # ---------- LLM routers and processors ----------
        def router(state: Dict[str, Any]) -> Dict[str, Any]:
            raw_input = state.get("input", "")
            prompt = PERCEPTION__DEFAULT_CFG["router_prompt"] + str(raw_input)
            result = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{
                    "role": "user",
                    "content": prompt
                }],
                response_model=InputType
            )
            return {**state, "category": result.category}

        builder.add_node("router", router)

        # ---------- Processors for each type of perception input ----------
        for cat in PERCEPTION__DEFAULT_CFG["categories"]:
            schema_obj = self.schema_config.get(cat)
            if schema_obj:
                model = schema_obj["model"]
                fields = schema_obj["fields"]
            else:
                model = DefaultSchema
                fields = {
                    "summary": {"map_to": "content"},
                    "source": {"map_to": "source"},
                    "priority": {"map_to": "meta.priority"},
                    "intent": {"map_to": "meta.intent"},
                    "entities": {"map_to": "meta.entities"},
                }
                print(f"[PerceptionModule][Info] No schema config found for category '{cat}', using DefaultSchema.")

            def make_validate_node(schema=cat):
                def validate(state: Dict[str, Any]) -> Dict[str, Any]:
                    raw = state.get("input", "")
                    if not raw or len(raw.strip()) < 5:
                        print(f"[Validate][Warning] Input for {schema} too short or empty, fallback triggered.")
                        return {"error": "Input too short", "skip": True}
                    return state

                return validate

            validate_node_name = f"{cat}_validate"
            builder.add_node(validate_node_name, make_validate_node())

            def make_processor(
                    schema_model=model,
                    field_map=fields,
                    schema = cat,
            ):
                def processor(
                        state: Dict[str, Any]
                ) -> Dict[str, Any]:
                    raw = state
                    prompt = PERCEPTION__DEFAULT_CFG["processor_prompts"].get(cat).format(
                        schema=schema,
                        raw_input=raw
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
                    print("[Processor][Debug] MemoryItem created:", memory_item.to_summary_line())
                    return {"processed": memory_item}
                return processor

            processor_node_name = f"{cat}_processor"
            builder.add_node(processor_node_name, make_processor())

            def enrich(state: Dict[str, Any]) -> Dict[str, Any]:
                memory_item = state.get("processed")
                if memory_item:
                    memory_item.meta["confidence_score"] = 0.95
                return {"processed": memory_item}

            enrich_node_name = f"{cat}_enrich"
            builder.add_node(enrich_node_name, enrich)

            builder.add_edge(validate_node_name, processor_node_name)
            builder.add_edge(processor_node_name, enrich_node_name)
            builder.add_edge(enrich_node_name, "merger")

        def route_category(state: Dict[str, Any]) -> str:
            category = state.get("category", "user_input")
            if isinstance(category, Enum):
                return category.value
            return category

        builder.add_conditional_edges(
            "router",
            route_category,
            {cat: f"{cat}_validate" for cat in PERCEPTION__DEFAULT_CFG["categories"]}
        )

        # ---------- Merge nodes ----------
        def merger(state: Dict[str, Any]) -> Dict[str, Any]:
            processed = state.get("processed")
            return {"events": [processed] if processed else []}

        builder.add_node("merger", merger)

        builder.set_entry_point("router")
        builder.set_finish_point("merger")
        
        return builder.compile()

    # ------------------------------------------------------------------ #
    #                       GUI
    # ------------------------------------------------------------------ #
    def _launch_gui(self):
        if getattr(self, "_gui_launched", False):
            return
        from .perception_gui import PerceptionGUI
        root = tk.Tk()
        gui = PerceptionGUI(self,root)
        gui.percept = lambda input_data: self.__call__(input_data)
        gui.run_agent_callback = self._run_agent_from_gui
        root.mainloop()

    def _run_agent_from_gui(
            self,
            input_text: str
    ):
        if not self.agent:
            print("[PerceptionModule] No agent graph attached.")
            return {"error": "No agent graph"}
        input_data = {"input": input_text}
        return self.agent.invoke(input_data)

    # ------------------------------------------------------------------ #
    #                       Call entry point
    # ------------------------------------------------------------------ #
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
                    agent.memory.add_perception(event.task_id, event)
        return result
