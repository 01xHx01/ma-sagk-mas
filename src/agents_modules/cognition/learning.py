# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import logging
from abc import ABC, abstractmethod
from typing import Any, List

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========
from src.prompts.prompt_registry import (
    CORRECTION_PAYLOAD_PROMPT,
    MID_FAILURE_ANALYSIS_PROMPT,
    IMMEDIATE_FEWSHOT_PROMPT,
    LONG_TERM_SUMMARY_PROMPT
)
from src.schemas.learning_schema import (
Reflection,
LearningInput,
ShortTermLearningOutput,
WorldModelCorrectionPayload,
LongTermLearningOutput,
FewShotExample,
MidLevelReflectionOutput
)

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: LearningStrategy
# ===================================================================
class LearningStrategy(ABC):
    @abstractmethod
    def immediate(self, *args, **kwargs) -> Any: ...
    @abstractmethod
    def short_term(self, *args, **kwargs) -> Any: ...
    @abstractmethod
    def long_term(self, *args, **kwargs) -> Any: ...

# ===================================================================
#                             CLASS: MultiTierLearning
# ===================================================================
class MultiTierLearning(LearningStrategy):
    """
    * immediate – observation caching / few-shot
    * short_term – ReAct + Reflexion with hierarchical reflexions
    * long_term – episodic → semantic derivation (summaries/KG)
    """
    def __init__(
            self,
            llm = None
    ):
        self.llm = llm
        logger.info("Initialized MultiTierLearning.")

    # ------------------------------------------------------------------ #
    #                       Immediate Learning
    # ------------------------------------------------------------------ #
    def immediate(
        self,
        task_type: str,
        strategy: str,
        current_input: str,
        examples: List[FewShotExample]
    ) -> str:
        """
        Construct a prompt using provided few-shot examples.
        These examples should come from ShortTermMemory.query_fewshots.
        """
        logger.info(
            f"[Immediate Learning] 🧠 Constructing prompt with {len(examples)} few-shot example(s) "
            f"for task_type='{task_type}', strategy='{strategy}'"
        )

        prompt = self._construct_fewshot_prompt(
            task_type=task_type,
            strategy=strategy,
            current_input=current_input,
            examples=examples
        )

        logger.debug(f"[Immediate Learning] 📄 Final prompt preview:\n{prompt[:300]}...")
        return prompt

    def reflection_to_fewshot(
        self,
        reflection_obj: Reflection,
        task_type: str,
        strategy: str,
        scenario: str = "",
    ) -> FewShotExample:
        """
        Use the LLM to convert a structured Reflection into a structured FewShotExample.
        The result should be written into ShortTermMemory by the caller.
        """
        logger.info(
            f"[Immediate Learning] 🔄 Converting reflection → few-shot "
            f"(task_type='{task_type}', strategy='{strategy}', scenario='{scenario}')"
        )

        parser = PydanticOutputParser(pydantic_object=FewShotExample)

        prompt = PromptTemplate(
            template=IMMEDIATE_FEWSHOT_PROMPT,
            input_variables=["reflection", "task_type", "strategy", "scenario"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )

        formatted_prompt = prompt.format(
            reflection=reflection_obj.model_dump_json(indent=2),
            task_type=task_type,
            strategy=strategy,
            scenario=scenario
        )

        logger.debug(f"[Immediate Learning] ✏️ Formatted prompt:\n{formatted_prompt[:300]}...")

        try:
            output = self.llm.invoke(formatted_prompt)
            raw_output = self._extract_content(output)
            logger.debug(f"[Immediate Learning] 🔍 LLM raw output:\n{raw_output[:200]}...")

            fewshot = parser.parse(raw_output.strip())
            fewshot.task_type = task_type
            fewshot.strategy = strategy
            fewshot.scenario = scenario

            logger.info("[Immediate Learning] ✅ Successfully parsed FewShotExample from reflection.")
            return fewshot

        except Exception as e:
            logger.warning(f"[Immediate Learning] ❌ Failed to parse FewShotExample: {e}")
            raise

    @staticmethod
    def _construct_fewshot_prompt(
            task_type: str,
            strategy: str,
            current_input: str,
            examples: List[FewShotExample]
    ) -> str:
        FEW_SHOT_PROMPT_TEMPLATE = """\
        ### Task Type: {task_type}
        ### Strategy: {strategy}
        {context_hint}

        Here are similar examples:
        {fewshot_block}

        Now, solve this input:
        Input: {current_input}
        Output:
        """

        fewshot_block = "\n\n".join([
            f"Input: {ex.example_input}\nOutput: {ex.example_output}" +
            (f"\nCorrection: {ex.correction_note}" if ex.correction_note else "")
            for ex in examples
        ])

        return FEW_SHOT_PROMPT_TEMPLATE.format(
            task_type=task_type,
            strategy=strategy,
            context_hint=examples[0].context_hint if examples and examples[0].context_hint else "",
            fewshot_block=fewshot_block,
            current_input=current_input
        )

    # ------------------------------------------------------------------ #
    #                       Short-Term Learning
    # ------------------------------------------------------------------ #
    def short_term(
            self,
            learning_input: LearningInput,
    ) -> ShortTermLearningOutput:
        """
        Unified short-term learning method with multi-level reflection.
        """
        identity = learning_input.identity
        level = learning_input.level

        agent_id = identity.agent_id
        task_id = identity.task_id
        task_type = identity.task_type

        logger.info(f"[Short-Term Learning] Task: {task_id}, Agent: {agent_id}, Level: {level}, Strategy: {learning_input.strategy_info.model_dump()} ")

        if level == "low":
            return self._reflect_low_level(
                execution=learning_input.execution,
                identity=learning_input.identity,
                llm=self.llm
            )
        elif level == "mid":
            return self._reflect_mid_level(
                execution=learning_input.execution,
                identity=learning_input.identity,
                strategy_info=learning_input.strategy_info,
                context_snips=learning_input.context_snips,
                llm=self.llm
            )
        else:
            raise ValueError(f"[short_term] Unsupported level: {level}")

    # ========== low-level: correction payload ==========
    def _reflect_low_level(
            self,
            execution,
            identity,
            llm
    ) -> ShortTermLearningOutput:
        base_parser = PydanticOutputParser(pydantic_object=WorldModelCorrectionPayload)
        parser = OutputFixingParser.from_llm(llm=llm, parser=base_parser)
        prompt = PromptTemplate(
            template=CORRECTION_PAYLOAD_PROMPT,
            input_variables=[
                "task_type",
                "action_name",
                "input",
                "result"
            ],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(
            task_type=identity.task_type,
            action_name=execution.action,
            input=execution.input,
            result=execution.result,
        )

        output = self.llm.invoke(formatted_prompt)
        wm_update = parser.parse(self._extract_content(output))

        return ShortTermLearningOutput(
            mode="short_term",
            wm_update=[wm_update],
            notes="low-level world model reflection"
        )

    # ========== mid-level: reasoning reflection ==========
    def _reflect_mid_level(
            self,
            execution,
            identity,
            strategy_info,
            context_snips,
            llm
    ) -> ShortTermLearningOutput:
        base_parser = PydanticOutputParser(pydantic_object=MidLevelReflectionOutput)
        parser = OutputFixingParser.from_llm(llm=llm, parser=base_parser)
        prompt = PromptTemplate(
            template=MID_FAILURE_ANALYSIS_PROMPT,
            input_variables=[
                "task_type",
                "context_snips",
                "reasoner",
                "planner",
                "input",
                "plan",
                "thought",
                "result",
                "error",
            ],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(
            task_type=identity.task_type,
            context_snips = context_snips,
            reasoner=strategy_info.used_reasoner_name,
            planner=strategy_info.used_planner_name,
            input=execution.input,
            plan = strategy_info.registered_planners,
            thought=execution.thought,
            result=execution.result,
            error="None",
        )
        output = self.llm.invoke(formatted_prompt)
        analysis = parser.parse(self._extract_content(output))
        return ShortTermLearningOutput(
                    mode="short_term",
                    planning_reflection=analysis.planning_reflection,
                    reasoning_reflection=analysis.reasoning_reflection,
                    notes=analysis.notes
                )

    # ------------------------------------------------------------------ #
    #                       Long-Term Learning
    # ------------------------------------------------------------------ #
    def long_term(
            self,
            input: LearningInput
    ) -> LongTermLearningOutput:
        episodes = input.episodes or []
        logger.info(f"[Long-Term Learning] Generating summary for {len(episodes)} episodes")

        trajectory_text = "\n".join(
            [f"Task {item.task_id}, "
             f"Strategy: {item.meta.get('strategy')}, "
             f"Errors: {item.meta.get('errors')}" for
             item in episodes]
        )

        base_parser = PydanticOutputParser(pydantic_object=LongTermLearningOutput)
        parser = OutputFixingParser.from_llm(llm=self.llm, parser=base_parser)

        prompt = PromptTemplate(
            template=LONG_TERM_SUMMARY_PROMPT,
            input_variables=["trajectory"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        formatted_prompt = prompt.format(trajectory=trajectory_text)
        output = self.llm.invoke(formatted_prompt)
        logger.debug(f"[Long-Term Learning] Formatted summary prompt: {formatted_prompt[:150]}...")

        parsed = parser.parse(self._extract_content(output))

        logger.info(f"[Long-Term Learning] Long-term summary generated.")

        return parsed

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_content(output: Any) -> str:
        text = output.content if hasattr(output, "content") else output
        return text.replace("\\_", "_")
