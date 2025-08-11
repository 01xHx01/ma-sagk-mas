# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import json
import re
from typing import Dict, Any, List, Optional, Literal
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========
from .got_manager import GoTManager, ThoughtNode
from src.prompts.prompt_registry import (
    LEAST_TO_MOST_PROMPT,
    FEW_SHOT_PROMPT,
    COT_DECOMPOSE_PROMPT,
    FAST_MINIMAL_PROMPT,
    GOT_PROMPT,
    SELF_REFINE_PROMPT,
    CONSTRAINT_DRIVEN_PROMPT,
    GOT_ASSEMBLE_PROMPT,
)
# ===================================================================
#                             Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================

# ========== Pydantic schema for forced output ==========
class SimpleSubtaskSchema(BaseModel):
    description: str

class MultiSimpleSubtasksSchema(BaseModel):
    subtasks: List[SimpleSubtaskSchema]

class SubtaskSchema(BaseModel):
    description: str = Field(
        ...,
        description="Human-readable description of the subtask"
    )
    estimated_steps: int = Field(
        ...,
        description="Estimated number of reasoning or action steps required"
    )
    dependencies: List[str] = Field(
        default_factory=list,
        description="Optional list of other subtask descriptions this one depends on"
    )
    step: Literal[
        "tool_use",
        "deep_reasoning",
        "primitive_reasoning",
        "final_assemble"
    ] = Field(
        ...,
        description="Execution step type for this subtask"
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Step-specific parameters:\n"
            "- For tool_use: {{'tool': <tool_name>, 'params': ...}}\n"
            "- For deep_reasoning: {{'strategy': <reasoner>, 'input': <question>}}\n"
            "- For primitive_reasoning: {{'strategy': <reasoner>, 'goal': <task_goal>}}\n"
            "- For final_assemble: {{'input': <summary or output hint>}}"
        )
    )
    meta: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Additional metadata for learning, strategy adjustment, risk control, etc."
    )

class PlanSchema(BaseModel):
    subtasks: List[SubtaskSchema]

def _extract_content(out: Any) -> str:
    return out.content if hasattr(out, "content") else str(out)


def _get_subtasks_from_plan(
    parsed,
    planner_name: str,
    available_steps: Dict[str, List[str]]
) -> List[Dict]:
    if isinstance(available_steps, list):
        available_steps = {name: [] for name in available_steps}

    subtasks = []

    for sub in parsed.subtasks:
        step = sub.step
        params = sub.params or {}

        # Always allow 'final_assemble' without checking availability
        if step != "final_assemble":
            if step not in available_steps:
                logger.warning(f"[{planner_name}] Discarding subtask with invalid step: '{step}'")
                continue

            if step == "tool_use":
                tool_name = params.get("tool")
                if tool_name not in available_steps[step]:
                    logger.warning(f"[{planner_name}] Discarding tool_use with invalid tool: '{tool_name}'")
                    continue

            elif step in {"deep_reasoning", "primitive_reasoning"}:
                strategy = params.get("strategy")
                if strategy not in available_steps[step]:
                    logger.warning(f"[{planner_name}] Discarding {step} with invalid strategy: '{strategy}'")
                    continue

        subtasks.append({
            "description": sub.description,
            "estimated_steps": sub.estimated_steps,
            "dependencies": sub.dependencies,
            "step": step,
            "params": params,
            "meta": sub.meta or {}
        })

    return subtasks

def _format_available_steps(available_steps: Dict[str, List[str]]) -> str:
    if not available_steps:
        return "- (no actions)"

    blocks = []
    for top_level, sub_steps in available_steps.items():
        if not sub_steps:
            blocks.append(f"- {top_level}: (no options)")
        else:
            formatted_subs = "\n".join(f"    - {s}" for s in sub_steps)
            blocks.append(f"- {top_level}:\n{formatted_subs}")
    return "\n".join(blocks)

def _prompt_constructor(
        goal,
        context,
        available_steps,
        prompt_template,
        plan_schema_class,
        llm,
):
    steps_block = _format_available_steps(available_steps)

    base_parser = PydanticOutputParser(pydantic_object=plan_schema_class)
    parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["goal","profile", "memory_context", "predicted_states", "steps_block"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    formatted_prompt = prompt.format(
        goal=goal,
        profile=context.get("profile", None),
        memory_context=context.get("memory_context", ""),
        predicted_states=context.get("predicted_states", ""),
        steps_block=steps_block,
    )

    return parser, formatted_prompt

# ===================================================================
#                             CLASS: BasePlanner
# ===================================================================
class BasePlanner:
    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: Dict[str, List[str]]
    ) -> List[Dict]:
        raise NotImplementedError("Must implement in subclass.")

# ===================================================================
#                             CLASS: LeastToMostPlanner
# ===================================================================
class LeastToMostPlanner(BasePlanner):
    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: Dict[str, List[str]]
    ) -> List[Dict]:
        logger.info(f"[LeastToMostPlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[LeastToMostPlanner] Context: {json.dumps(context, ensure_ascii=False)}")
        logger.debug(f"[LeastToMostPlanner] Available steps: {available_steps}")

        parser, formatted_prompt = _prompt_constructor(
            goal=goal,
            context=context,
            available_steps=available_steps,
            prompt_template=LEAST_TO_MOST_PROMPT,
            plan_schema_class = PlanSchema,
            llm = llm,
        )

        logger.debug(f"[LeastToMostPlanner] Formatted prompt preview: {formatted_prompt}...")

        try:
            llm_output = llm.invoke(formatted_prompt)
            content = _extract_content(llm_output).strip()
            logger.debug(f"[LeastToMostPlanner] Raw LLM output: {content}...")
            parsed = parser.parse(content)

            subtasks = _get_subtasks_from_plan(
                parsed,
                planner_name="LeastToMostPlanner",
                available_steps=available_steps
            )

            logger.info(f"[LeastToMostPlanner] Successfully parsed {len(subtasks)} subtasks.")
            return subtasks

        except Exception as e:
            logger.error(f"[LeastToMostPlanner] Parsing failed: {e}", exc_info=True)
            return [{
                "description": goal,
                "estimated_steps": 1,
                "dependencies": [],
                "step": "default_action",
                "params": {}
            }]

# ===================================================================
#                             CLASS: FewShotPlanner
# ===================================================================
class FewShotPlanner(BasePlanner):
    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: Dict[str, List[str]]
    ) -> List[Dict]:
        logger.info(f"[FewShotPlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[FewShotPlanner] Context: {json.dumps(context, ensure_ascii=False)}")
        logger.debug(f"[FewShotPlanner] Available steps: {available_steps}")

        parser, formatted_prompt = _prompt_constructor(
            goal=goal,
            context=context,
            available_steps=available_steps,
            prompt_template=FEW_SHOT_PROMPT,
            plan_schema_class = PlanSchema,
            llm=llm,
        )

        logger.debug(f"[FewShotPlanner] Formatted prompt: {formatted_prompt}")

        try:
            llm_output = llm.invoke(formatted_prompt)
            content = _extract_content(llm_output).strip()
            logger.debug(f"[FewShotPlanner] Raw LLM output: {content}...")
            parsed = parser.parse(_extract_content(content))

            subtasks = _get_subtasks_from_plan(
                parsed,
                planner_name="CoTDecompPlanner",
                available_steps=available_steps
            )
            logger.info(f"[FewShotPlanner] Parsed {len(subtasks)} subtasks.")
            return subtasks

        except Exception as e:
            logger.error(f"[FewShotPlanner] Decomposition failed: {e}", exc_info=True)
            return [{
                "description": goal,
                "estimated_steps": 1,
                "dependencies": [],
                "step": "default_action",
                "params": {"info": goal}
            }]

# ===================================================================
#                             CLASS: CoTDecompPlanner
# ===================================================================
class CoTDecompPlanner(BasePlanner):
    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: Dict[str, List[str]]
    ) -> List[Dict]:
        logger.info(f"[CoTDecompPlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[CoTDecompPlanner] Context: {json.dumps(context, ensure_ascii=False)}")
        logger.debug(f"[CoTDecompPlanner] Available steps: {available_steps}")

        parser, formatted_prompt = _prompt_constructor(
            goal=goal,
            context=context,
            available_steps=available_steps,
            prompt_template=COT_DECOMPOSE_PROMPT,
            plan_schema_class = PlanSchema,
            llm=llm,
        )

        logger.debug(f"[CoTDecompPlanner] Formatted prompt: {formatted_prompt}")

        try:
            llm_output = llm.invoke(formatted_prompt)
            content = _extract_content(llm_output).strip()
            logger.debug(f"[CoTDecompPlanner] Raw LLM output: {content}...")
            parsed = parser.parse(_extract_content(content))

            subtasks = _get_subtasks_from_plan(
                parsed,
                planner_name="CoTDecompPlanner",
                available_steps=available_steps
            )

            logger.info(f"[CoTDecompPlanner] Parsed {len(subtasks)} subtasks successfully.")
            return subtasks

        except Exception as e:
            logger.error(f"[CoTDecompPlanner] Decomposition failed: {e}", exc_info=True)
            return [{
                "description": goal,
                "estimated_steps": 1,
                "dependencies": [],
                "step": "default_action",
                "params": {"explanation": goal}
            }]

# ===================================================================
#                             CLASS: FastMinimalPlanner
# ===================================================================
class FastMinimalPlanner(BasePlanner):
    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: Dict[str, List[str]]
    ) -> List[Dict]:
        logger.info(f"[FastMinimalPlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[FastMinimalPlanner] Available steps: {available_steps}")

        base_parser = PydanticOutputParser(pydantic_object=PlanSchema)
        parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)

        steps_block = "\n".join(f"- {step}" for step in available_steps) or "- (no actions)"
        prompt = PromptTemplate(
            template=FAST_MINIMAL_PROMPT,
            input_variables=["profile","goal", "steps_block"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )

        formatted_prompt = prompt.format(
            profile = context.get("profile", None),
            goal=goal,
            steps_block=steps_block,
        )
        logger.debug(f"[FastMinimalPlanner] Formatted prompt preview: {formatted_prompt}...")

        try:
            llm_output = llm.invoke(formatted_prompt)
            content = _extract_content(llm_output).strip()
            logger.debug(f"[FastMinimalPlanner] Raw LLM output: {content}...")

            parsed = parser.parse(_extract_content(content))
            subtasks = _get_subtasks_from_plan(
                parsed,
                planner_name="FastMinimalPlanner",
                available_steps=available_steps
            )
            logger.info(f"[FastMinimalPlanner] ✅ Goal treated as atomic. Generated {len(subtasks)} subtasks.")

            return subtasks

        except Exception as e:
            logger.error(f"[FastMinimalPlanner] Parsing failed: {e}", exc_info=True)
            return [{
                "description": goal,
                "estimated_steps": 1,
                "dependencies": [],
                "step": "default_action",
                "params": {"info": goal}
            }]

# ===================================================================
#                             CLASS: GoTPlanner
# ===================================================================
class GoTPlanner(BasePlanner):
    def __init__(self):
        self.got_manager = GoTManager()

    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: Dict[str, List[str]]
    ) -> List[Dict]:
        logger.info(f"[GoTPlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[GoTPlanner] Context: {json.dumps(context, ensure_ascii=False)}")
        logger.debug(f"[GoTPlanner] Available steps: {available_steps}")

        max_depth = 3
        max_branch = 3

        profile = context.get("profile", None)

        memory_context = json.dumps(context.get("memory_context", {}), ensure_ascii=False, indent=2)
        predicted_states = json.dumps(context.get("predicted_states", {}), ensure_ascii=False, indent=2)

        context_summary = (
            f"### Your capabilities profile are ###\n{profile}\n\n"
            f"### Memory Context ###\n{memory_context}\n\n"
            f"### Predicted World States ###\n{predicted_states}\n\n"
        )
        logger.debug(f"[GoTPlanner] Context summary preview: {context_summary}...")

        root_id = self.got_manager.add_thought(
            content=goal,
            score=0.5,
            level="root",
            meta={
                "suggested_action": "analyze_goal",
                "predicted_reward": 0.5,
                "risk_level": "medium",
                "strategy": "GoT"
            }
        )
        logger.info(f"[GoTPlanner] ✅ Added root thought node: {goal}")

        self._recursive_decompose(
            parent_id=root_id,
            parent_content=goal,
            context_summary=context_summary,
            llm=llm,
            available_steps=available_steps,
            depth=1,
            max_depth=max_depth,
            max_branch=max_branch
        )

        logger.info("[GoTPlanner] 🧹 Pruning low score thoughts...")
        self.got_manager.prune_low_score(threshold=0.3)
        graph_data = self.got_manager.export_graph()
        graph_data = self._deduplicate_and_merge(graph_data)

        subtasks: List[Dict] = []
        for node_id, node_data in graph_data["nodes"].items():
            node = ThoughtNode.model_validate(node_data)
            assigned_step = self._assign_action(node.content, available_steps)

            if assigned_step not in {"tool_use", "deep_reasoning", "primitive_reasoning", "final_assemble"}:
                logger.warning(f"[GoTPlanner] ⚠️ Invalid step '{assigned_step}' → fallback to 'primitive_reasoning'")
                assigned_step = "primitive_reasoning"

            params = {"info": node.content, "auto_generated": True}

            subtask = SubtaskSchema(
                description=node.content,
                estimated_steps=1,
                dependencies=[graph_data["nodes"][pid]["content"] for pid in node.parent_ids],
                step=assigned_step,
                params=params,
                meta=node.meta
            )

            subtasks.append({
                "description": subtask.description,
                "estimated_steps": subtask.estimated_steps,
                "dependencies": subtask.dependencies,
                "step": subtask.step,
                "params": subtask.params,
                "meta": subtask.meta
            })

        final_subtasks = self._llm_assemble_prune(
            subtasks=subtasks,
            context_summary=context_summary,
            llm=llm
        )
        logger.info(f"[GoTPlanner] ✅ Decomposition complete. Generated {len(final_subtasks)} subtasks.")
        return final_subtasks

    def _recursive_decompose(
            self,
            parent_id,
            parent_content,
            context_summary,
            llm,
            available_steps,
            depth,
            max_depth,
            max_branch
    ):
        if depth >= max_depth:
            logger.debug(f"[GoTPlanner] Max depth {max_depth} reached at content: {parent_content}")
            return

        logger.info(f"[GoTPlanner] 🔎 Decomposing at depth {depth} | Parent content: {parent_content}")

        base_parser  = PydanticOutputParser(pydantic_object=MultiSimpleSubtasksSchema)
        parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)
        prompt = PromptTemplate(
            template=GOT_PROMPT,
            input_variables=[
                "parent_content",
                "steps_block",
                "max_branch",
                "context_summary"
            ],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(
            parent_content=parent_content,
            steps_block=_format_available_steps(available_steps),
            max_branch=max_branch,
            context_summary=context_summary
        )
        logger.debug(f"[GoTPlanner] Prompt preview (depth {depth}): {formatted_prompt}...")

        try:
            llm_output = llm.invoke(formatted_prompt)
            llm_output_text = _extract_content(llm_output).strip()
            llm_text = re.sub(r"```[a-zA-Z0-9]*\n([\s\S]*?)```", r"\1", llm_output_text)
            logger.debug(f"[GoTPlanner] LLM output preview (depth {depth}): {llm_output_text}...")

            if llm_text.startswith("{'") or llm_text.startswith("[{'"):
                logger.warning(
                    f"[GoTPlanner] Detected pseudo-JSON with single quotes, attempting to fix at depth {depth}")
                llm_text = re.sub(r"'", '"', llm_output_text)

            json_obj = json.loads(llm_text)

            if isinstance(json_obj, list):
                json_obj = {"subtasks": json_obj}

            parsed_subtask = parser.parse(json.dumps(json_obj))

            for subtask in parsed_subtask.subtasks:
                logger.info(f"[GoTPlanner] ✅ Parsed subtask at depth {depth}: {subtask.description}")

                child_meta = {
                    "strategy": "GoT",
                    "depth": depth,
                    "risk_level": "medium" if depth < 2 else "low",
                    "predicted_reward": 0.6 - 0.1 * depth
                }

                child_id = self.got_manager.add_thought(
                    content=subtask.description,
                    parent_ids=[parent_id],
                    score=0.7 - 0.1 * depth,
                    level=f"depth_{depth}",
                    meta=child_meta
                )
                logger.info(f"[GoTPlanner] ✅ Parsed {len(parsed_subtask.subtasks)} subtasks at depth {depth}")

                self._recursive_decompose(
                    parent_id=child_id,
                    parent_content=subtask.description,
                    context_summary=context_summary,
                    llm=llm,
                    available_steps=available_steps,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_branch=max_branch
                )

        except Exception as e:
            logger.error(f"[GoTPlanner] ❌ Parsing failed at depth {depth}: {e}", exc_info=True)

    def _llm_assemble_prune(
            self,
            subtasks: List[Dict],
            context_summary: str,
            llm
    ) -> List[Dict]:
        """
        Use a language model (LLM) to process a list of subtasks by:
        - clustering,
        - pruning redundant or irrelevant entries,
        - sorting them logically,
        and finally producing a valid plan conforming to the PlanSchema.
        """
        logger.info("Starting LLM-based task assembly and pruning.")

        # Setup the structured output parser
        base_parser = PydanticOutputParser(pydantic_object=PlanSchema)
        parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)
        logger.debug("Initialized parsers with PlanSchema.")

        # Prepare the prompt using the provided template and variables
        prompt = PromptTemplate(
            template=GOT_ASSEMBLE_PROMPT,
            input_variables=["raw_subtasks", "context_summary"],
            partial_variables={
                "format_instructions": parser.get_format_instructions()
            }
        )
        formatted_prompt = prompt.format(
            raw_subtasks=json.dumps(subtasks, ensure_ascii=False, indent=2),
            context_summary=context_summary
        )
        logger.debug("Formatted prompt ready for LLM.")

        # Invoke the LLM with the formatted input
        llm_output = llm.invoke(formatted_prompt)
        logger.info("Received response from LLM.")

        # Extract and parse the structured content
        extracted_text = _extract_content(llm_output)
        logger.debug("Extracted content from LLM output.")

        try:
            plan_obj: PlanSchema = parser.parse(extracted_text)
            logger.info("Parsed LLM output into PlanSchema successfully.")
        except Exception as e:
            logger.error(f"Failed to parse LLM output: {e}")
            raise

        # Convert the plan into a list of dictionaries to match return format expectations
        result = [task.model_dump() for task in plan_obj.subtasks]
        logger.info(f"Returning {len(result)} structured subtasks.")

        return result

    @staticmethod
    def _assign_action(content, available_steps):
        for step in available_steps:
            if step.lower() in content.lower():
                return step
        return "default_action"

    @staticmethod
    def _deduplicate_and_merge(graph_data: Dict) -> Dict:
        """
        Deduplicate nodes by content and merge parent_ids & children_ids.
        Returns cleaned graph_data.
        """
        content_map = {}
        to_remove = []

        for node_id, node_data in graph_data["nodes"].items():
            content = node_data["content"].strip()

            if content in content_map:
                existing_id = content_map[content]
                existing_node = graph_data["nodes"][existing_id]

                existing_node["parent_ids"] = list(set(existing_node["parent_ids"] + node_data["parent_ids"]))

                existing_node["children_ids"] = list(set(existing_node["children_ids"] + node_data["children_ids"]))

                to_remove.append(node_id)

                for child_id in node_data["children_ids"]:
                    child_node = graph_data["nodes"][child_id]
                    child_node["parent_ids"] = [existing_id if pid == node_id else pid for pid in child_node["parent_ids"]]

            else:
                content_map[content] = node_id

        for nid in to_remove:
            graph_data["nodes"].pop(nid, None)

        graph_data["root_ids"] = [nid for nid in graph_data["root_ids"] if nid in graph_data["nodes"]]

        return graph_data

# ===================================================================
#                             CLASS: SelfRefinePlanner
# ===================================================================
class SelfRefinePlanner(BasePlanner):
    def decompose(
            self,
            goal: str,
            context: dict,
            llm,
            available_steps: Dict[str, List[str]]
    ) -> list[dict]:
        logger.info(f"[SelfRefinePlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[SelfRefinePlanner] Context: {json.dumps(context, ensure_ascii=False)}")
        logger.debug(f"[SelfRefinePlanner] Available steps: {available_steps}")

        # ============== Setup parser ==============
        base_parser = PydanticOutputParser(pydantic_object=PlanSchema)
        parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)

        # ============== Prepare context hint ==============
        memory_context = json.dumps(context.get("memory_context", {}), ensure_ascii=False, indent=2)
        predicted_states = json.dumps(context.get("predicted_states", {}), ensure_ascii=False, indent=2)
        hint_str = "\n".join(memory_context) if memory_context else "No specific hints."
        steps_block = _format_available_steps(available_steps)

        logger.debug(f"[SelfRefinePlanner] Memory context: {memory_context}")
        logger.debug(f"[SelfRefinePlanner] Predicted states: {predicted_states}")

        # ============== Draft prompt ==============
        draft_prompt = PromptTemplate(
            template=SELF_REFINE_PROMPT,
            input_variables=["profile","goal", "steps_block", "constraints", "hints"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        formatted_draft = draft_prompt.format(
            profile=context.get("profile", None),
            goal=goal,
            steps_block=steps_block,
            constraints=predicted_states,
            hints=hint_str,
        )
        logger.debug(f"[SelfRefinePlanner] Draft prompt preview: {formatted_draft}...")

        draft_output = llm.invoke(formatted_draft)
        draft_text = _extract_content(draft_output).strip()
        logger.debug(f"[SelfRefinePlanner] Draft LLM output preview: {draft_text}...")

        # ============== Feedback prompt ==============
        feedback_prompt_str = (
            "Provide critical feedback to improve the above draft subtasks. "
            "Focus on missing dependencies, incorrect steps, or unclear descriptions.\n\n"
            "Draft subtasks:\n{draft}\n\nFeedback:"
        )
        feedback_prompt = PromptTemplate(
            template=feedback_prompt_str,
            input_variables=["draft"]
        )
        formatted_feedback = feedback_prompt.format(draft=draft_text)
        logger.debug(f"[SelfRefinePlanner] Feedback prompt preview: {formatted_feedback}...")

        feedback_output = llm.invoke(formatted_feedback)
        feedback_text = _extract_content(feedback_output).strip()
        logger.debug(f"[SelfRefinePlanner] Feedback LLM output preview: {feedback_text}...")

        # ============== Refine prompt ==============
        refine_template = (
            "Refine the initial draft subtasks using the feedback below. "
            "Provide the final improved subtasks in JSON format as described.\n\n"
            "Draft:\n{draft}\n\n"
            "Feedback:\n{feedback}\n\n"
            
            "Return only the final JSON object, "
            "no explanation or schema description "
            "in the following format instructions:\n."
            "{format_instructions}"
        )
        refine_prompt = PromptTemplate(
            template=refine_template,
            input_variables=["draft", "feedback"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        formatted_refine = refine_prompt.format(
            draft=draft_text,
            feedback=feedback_text,
        )
        logger.debug(f"[SelfRefinePlanner] Refine prompt preview: {formatted_refine}...")

        refine_output = llm.invoke(formatted_refine)
        refined_text = _extract_content(refine_output).strip()
        logger.debug(f"[SelfRefinePlanner] Refine LLM output preview: {refined_text}...")

        # ============== Parse final plan ==============
        try:
            final_plan = parser.parse(refined_text)
            logger.info(f"[SelfRefinePlanner] ✅ Successfully parsed final plan with {len(final_plan.subtasks)} subtasks.")

            subtasks = []

            for sub in final_plan.subtasks:
                step = sub.step
                params = sub.params or {}

                # Allow 'final_assemble' even if not in available_steps
                if step != "final_assemble":
                    if step not in available_steps:
                        logger.warning(
                            f"[SelfRefinePlanner] ⚠️ Step '{step}' not in available_steps, skipping subtask: {sub.description}")
                        continue

                    # Extract identifier: tool or strategy
                    if step == "tool_use":
                        tool_name = params.get("tool")
                        if tool_name not in available_steps[step]:
                            logger.warning(
                                f"[SelfRefinePlanner] ⚠️ Tool '{tool_name}' not in available_tools, skipping.")
                            continue
                    elif step in {"deep_reasoning", "primitive_reasoning"}:
                        strategy_name = params.get("strategy")
                        if strategy_name not in available_steps[step]:
                            logger.warning(
                                f"[SelfRefinePlanner] ⚠️ Reasoning strategy '{strategy_name}' not available, skipping.")
                            continue

                # Fill in defaults if needed
                if sub.params is None:
                    sub.params = {}
                if sub.meta is None:
                    sub.meta = {}

                subtasks.append({
                    "description": sub.description,
                    "estimated_steps": sub.estimated_steps,
                    "dependencies": sub.dependencies,
                    "step": sub.step,
                    "params": sub.params,
                    "meta": sub.meta,
                })

            logger.info(f"[SelfRefinePlanner] ✅ Returning {len(subtasks)} valid subtasks.")
            return subtasks

        except Exception as e:
            logger.error(f"[SelfRefinePlanner] ❌ Parsing final refined plan failed: {e}", exc_info=True)
            return [{
                "description": goal,
                "estimated_steps": 1,
                "dependencies": [],
                "step": "default_action",
                "params": {"info": goal}
            }]

# ===================================================================
#                             CLASS: ConstraintDrivenPlanner
# ===================================================================
class ConstraintDrivenPlanner(BasePlanner):
    def decompose(self, goal, context, llm, available_steps):
        logger.info(f"[ConstraintDrivenPlanner] 🚀 Start decomposition | Goal: {goal}")
        logger.debug(f"[ConstraintDrivenPlanner] Context: {json.dumps(context, ensure_ascii=False)}")
        logger.debug(f"[ConstraintDrivenPlanner] Available steps: {available_steps}")

        constraints = context.get("plan_constraints", {})
        base_parser  = PydanticOutputParser(pydantic_object=PlanSchema)
        parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)
        steps_block = "\n".join(f"- {step}" for step in available_steps) or "- (no actions)"
        prompt = PromptTemplate(
            template = CONSTRAINT_DRIVEN_PROMPT,
            input_variables=["profile","goal", "constraints", "memory_context", "predicted_states", "steps_block"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(
            profile=context.get("profile", None),
            goal = goal,
            constraints = constraints,
            memory_context=context.get("memory_context", ""),
            predicted_states=context.get("predicted_states", ""),
            steps_block=steps_block,
        )

        logger.debug(f"[ConstraintDrivenPlanner] Formatted prompt preview: {formatted_prompt}...")

        try:
            llm_output = llm.invoke(formatted_prompt)
            content = _extract_content(llm_output).strip()
            logger.debug(f"[ConstraintDrivenPlanner] Raw LLM output: {content}...")

            parsed = parser.parse(_extract_content(content))

            subtasks = _get_subtasks_from_plan(
                parsed,
                planner_name="ConstraintDrivenPlanner",
                available_steps=available_steps
            )

            logger.info(f"[ConstraintDrivenPlanner] Parsed {len(subtasks)} subtasks successfully.")

            return subtasks

        except Exception as e:
            logger.error(f"[ConstraintDrivenPlanner] Decomposition failed: {e}", exc_info=True)
            return [{
                "description": goal,
                "estimated_steps": 1,
                "dependencies": [],
                "step": "default_action",
                "params": {"explanation": goal}
            }]

PLANNER_FACTORY: Dict[str, type[BasePlanner]] = {
    "least_to_most": LeastToMostPlanner,
    "few_shot": FewShotPlanner,
    "cot_decomp": CoTDecompPlanner,
    "fast_minimal": FastMinimalPlanner,
    "got": GoTPlanner,
    "self_refine": SelfRefinePlanner,
    "constraint": ConstraintDrivenPlanner,
}

def build_planner(name: str, **kwargs) -> BasePlanner:
    """Factory function to create planner instances dynamically."""
    logger.info(f"[build_planner] Requested planner: '{name}' with kwargs: {kwargs}")
    if name not in PLANNER_FACTORY:
        logger.error(f"[build_planner] Unsupported planner name '{name}'. Available planners: {list(PLANNER_FACTORY.keys())}")
        raise ValueError(f"Unsupported planner '{name}'")

    cls = PLANNER_FACTORY[name]
    logger.debug(f"Resolved planner class: {cls}")

    from inspect import signature
    accepted = {
        p.name
        for p in signature(cls.__init__).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name != "self"
    }
    logger.debug(f"[build_planner] Accepted init parameters for '{name}': {accepted}")
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    logger.info(f"[build_planner] Planner '{name}' instance created successfully.")

    return cls(**filtered) # type: ignore
