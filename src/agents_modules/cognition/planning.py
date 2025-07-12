# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Dict, Any, List
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========

# ===================================================================
#                             Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================

# ========== Pydantic schema for forced output ==========
class SubtaskSchema(BaseModel):
    description: str = Field(
        ...,
        description="Description of the subtask"
    )
    estimated_steps: int = Field(
        ...,
        description="Estimated steps needed to complete"
    )
    dependencies: List[str] = Field(
        default_factory=list,
        description="Optional list of subtask dependencies"
    )
    step: str = Field(
        ...,
        description="Executable action step name"
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Params for action"
    )

class PlanSchema(BaseModel):
    subtasks: List[SubtaskSchema]

def extract_content(out: Any) -> str:
    return out.content if hasattr(out, "content") else str(out)

# ===================================================================
#                             CLASS: BasePlanner
# ===================================================================
class BasePlanner:
    def decompose(
            self,
            goal: str,
            context: Dict[str, Any],
            llm,
            available_steps: list[str]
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
            available_steps: list[str]
    ) -> List[Dict]:
        parser = PydanticOutputParser(pydantic_object=PlanSchema)

        steps_block = "\n".join(f"- {step}" for step in available_steps) or "- (no actions)"

        prompt_template = (
            "You are a planner that decomposes a complex goal into a list of "
            "executable subtasks **and returns ONLY JSON**.\n\n"
            "🟢 **CRITICAL CONSTRAINT**\n"
            "Choose the action `step` strictly from the list below; **do NOT invent new steps**.\n"
            "## ALLOWED_ACTIONS\n"
            "{steps_block}\n\n"
            "For each subtask, include exactly these fields:\n"
            "- description: A short description of what to do\n"
            "- estimated_steps: An integer indicating steps required\n"
            "- dependencies: A list of string IDs this subtask depends on\n"
            "- step: The exact action name from ALLOWED_ACTIONS\n"
            "- params: A JSON dictionary with parameters required for execution\n\n"
            "Here is an example of the required format:\n"
            "[{{\n"
            "  \"description\": \"Check and adjust feeder speed\",\n"
            "  \"estimated_steps\": 1,\n"
            "  \"dependencies\": [],\n"
            "  \"step\": \"adjust_speed\",\n"
            "  \"params\": {{\"percent\": -10}}\n"
            "}}]\n\n"
            "Your entire output **must** be a JSON array of subtasks, with NO extra text or explanations.\n\n"
            "Goal: {goal}\n\n"
            "{format_instructions}"
        )

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["goal", "steps_block"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        formatted_prompt = prompt.format(goal=goal, steps_block=steps_block)

        try:
            llm_output = llm.invoke(formatted_prompt)
            parsed = parser.parse(extract_content(llm_output))

            subtasks: List[Dict] = []
            for sub in parsed.subtasks:
                if sub.step not in available_steps:
                    print(f"[Planner] Discarding subtask with invalid step: {sub.step}")
                    continue
                subtasks.append({
                    "description": sub.description,
                    "estimated_steps": sub.estimated_steps,
                    "dependencies": sub.dependencies,
                    "step": sub.step,
                    "params": sub.params,
                })
            return subtasks

        except Exception as e:
            print(f"[Planning] Parsing failed: {e}")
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
            available_steps: list[str]
    ) -> List[Dict]:
        examples = (
            "Example:\n"
            "Goal: Prepare a presentation\n"
            "Subtasks:\n"
            "- Research the topic\n"
            "- Create slides\n"
            "- Rehearse presentation\n\n"
        )

        prompt = PromptTemplate(
            template=examples + "Goal: {goal}\nSubtasks:\n-",
            input_variables=["goal"]
        )

        formatted_prompt = prompt.format(goal=goal)

        try:
            resp = extract_content(llm.invoke(formatted_prompt)).strip()
            lines = [l.strip("- ").strip() for l in resp.split("\n") if l.strip()]
            subtasks = [
                {
                    "description": line,
                    "estimated_steps": 1,
                    "dependencies": [],
                    "step": "default_action",
                    "params": {"info": line},
                }
                for line in lines
            ]
            return subtasks
        except Exception as e:
            print(f"[FewShotPlanner] Decomposition failed: {e}")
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
            available_steps: list[str]
    ) -> List[Dict]:
        prompt_template = (
            "Break down the goal step by step in a chain-of-thought manner, explaining each subtask clearly.\n\n"
            "Goal: {goal}\n"
            "Chain-of-thought breakdown:\n"
        )

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["goal"]
        )

        formatted_prompt = prompt.format(goal=goal)

        try:
            resp = extract_content(llm.invoke(formatted_prompt)).strip()
            lines = [l.strip() for l in resp.split("\n") if l.strip()]
            subtasks = [
                {
                    "description": line,
                    "estimated_steps": 2,
                    "dependencies": [],
                    "step": "default_action",
                    "params": {"explanation": line}
                }
                for line in lines
            ]
            return subtasks
        except Exception as e:
            print(f"[CoTDecompPlanner] Decomposition failed: {e}")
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
            available_steps: list[str]
    ) -> List[Dict]:
        # Minimal decomposition: treat as one atomic task
        return [{
            "description": goal,
            "estimated_steps": 1,
            "dependencies": [],
            "step": "default_action",
            "params": {"info": goal}
        }]
