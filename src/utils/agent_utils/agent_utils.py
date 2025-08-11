"""
@File: langchain_benchmarks_agent$.py
@Author: 10045
@Date: 2025/8/2
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
from __future__ import annotations

# ========== Standard Library ==========
import json
import string
import textwrap
import logging
import time
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ========== Third-Party Packages ==========
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem, MsgRole
from src.prompts.prompt_registry import (
    ENRICH_MEMORY_PROMPT,
)
from src.schemas.agent_schema import (
MetaScoreSchema,
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS
# ===================================================================
@dataclass
class PromptContext:
    """Container describing every *possible* context block that might feed into a prompt.

    Only ``question`` is required. Any *None*/empty fields are ignored when rendering.  Lists are
    automatically truncated to the first *max_items* to keep prompts manageable.
    """

    # ---- Core fields ---------------------------------------------------
    question: Optional[str] = None
    agent_profile: Optional[str] = None
    task_context: Optional[str] = None

    # ---- Rich context --------------------------------------------------
    world_state: Optional[Dict[str, Any]] = None
    memory_context: Optional[Dict[str, List[str]]] = None
    predicted_states: Optional[Dict[str, Any]] = None

    # ---- Reasoning trace ----------------------------------------------
    intermediate_steps: Optional[List[str]] = None
    tools_used: Optional[List[Dict[str, Any]]] = None

    # ---- Output control ------------------------------------------------
    format_instructions: Optional[str] = None

    # ---- Render options (not part of prompt) ---------------------------
    max_items: int = field(default=5, repr=False)

# ===================================================================
#                             METHOD
# ===================================================================
def extract_content(out: Any) -> str:
    return out.content if hasattr(out, "content") else str(out)

def task_feedback(
    feedback: Dict[str, Any],
    *,
    task_id: str,
    agent_id: str,
) -> MemoryItem:
    """Convert structured execution metrics into a MemoryItem for the feedback channel."""
    text_summary = (
        f"Task Success: {feedback.get('success', True)}\n"
        f"Completion Time: {feedback.get('completion_time', 'N/A')} seconds\n"
        f"Resource Cost: {feedback.get('resource_cost', 'N/A')}\n"
        f"Errors: {feedback.get('errors', 'N/A')}\n"
        f"Productivity Score: {feedback.get('productivity_score', 'N/A')}\n"
        f"Safety Violation: {feedback.get('safety_violation', False)}\n"
        f"Batch Success Rate: {feedback.get('batch_success_rate', 1.0)}\n"
        f"Defect Rate: {feedback.get('defect_rate', 0.0)}\n"
        f"Cycle Time: {feedback.get('cycle_time', 100.0)}\n"
        f"Energy Consumption: {feedback.get('energy_consumption', 50.0)}\n"
    )

    mem_item = MemoryItem(
        task_id=task_id,
        agent_id=agent_id,
        type="task_feedback",
        msg_role=MsgRole.FEEDBACK,
        content=text_summary,
        context="execution_feedback",
        status="success" if feedback.get("success", True) else "failed",
        meta=feedback,
        ts=time.time(),
    )  # type: ignore
    return mem_item

def parse_pddl(pddl_text: str) -> List[Dict[str, Any]]:
    """
    Parse a simplified PDDL plan returned by an LLM into structured action steps.

    Notes:
    - Descriptive sections such as init, :goal, :requirements, :objects are ignored.
    - Only valid executable actions like (move A B) are extracted.

    Args:
        pddl_text (str): Raw PDDL plan string.

    Returns:
        List[Dict[str, Any]]: List of parsed action steps with parameter mapping.
    """
    # Step 1️⃣: Remove comments and normalize whitespace
    text = re.sub(r";.*", "", pddl_text, flags=re.MULTILINE)  # Strip comments
    text = " ".join(text.split())  # Flatten into a single line

    # Step 2️⃣: Remove non-action sections like (:init ...), (:goal ...)
    text = re.sub(r"\(\s*:\w+[^)]*\)", "", text)

    # Step 3️⃣: Match action calls (e.g., (move A B))
    action_pattern = re.compile(r"\(\s*(\w+)\s+([^()]+?)\)")
    token_pattern = re.compile(r"[A-Za-z0-9_\-]+")

    plan = []
    for action, param_str in action_pattern.findall(text):
        tokens = token_pattern.findall(param_str)
        params = {f"arg{i+1}": token for i, token in enumerate(tokens)}
        plan.append({
            "action": action.lower(),
            "params": params
        })

    return plan

def enrich_method(
    state: Dict[str, Any],
    llm: Any = None,
    stm=None,
    agent_profile=None,
    world_state=None,
    task_context=None
):
    """
    Enrich a perception_item by predicting meta-fields using LLM first, with a fallback heuristic.
    """
    mi = state.get("perception_item")
    if not mi:
        logger.warning("[Enrich Node] No perception_item found, skipping enrichment.")
        return state

    meta = mi.meta

    # Query STM for similar items
    num_similars = 0
    avg_score = 0.0

    if stm and getattr(stm, "use_vectors", False) and getattr(stm, "index", None):
        try:
            similar_items = stm.query(mi.content, k=5)
            scores = [item["score"] for item in similar_items]
            num_similars = len(similar_items)
            avg_score = sum(scores) / max(num_similars, 1)
            avg_score = max(0.0, min(avg_score, 1.0))
            logger.info(f"[Enrich Node] STM similar items: {num_similars}, avg score: {avg_score:.3f}")
        except Exception as e:
            logger.error(f"[Enrich Node] STM query error: {e}", exc_info=True)

    # Build context block
    context_block = {
        "task_context": task_context or "",
        "agent_profile": agent_profile.to_dict() if agent_profile else {},
        "world_state": world_state or {},
    }

    llm_success = False

    if llm:
        try:
            base_parser = PydanticOutputParser(pydantic_object=MetaScoreSchema)
            parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)
            prompt = PromptTemplate(
                template=ENRICH_MEMORY_PROMPT,
                input_variables=[
                    "content",
                    "num_similars",
                    "avg_score",
                    "task_context",
                    "agent_profile",
                    "world_state"
                ],
                partial_variables={"format_instructions": parser.get_format_instructions()},
            )
            formatted_prompt = prompt.format(
                content=mi.content,
                num_similars=num_similars,
                avg_score=avg_score,
                task_context=context_block["task_context"],
                agent_profile=context_block["agent_profile"],
                world_state=context_block["world_state"],
            )

            raw_output = llm.invoke(formatted_prompt)
            logger.debug(f"[Enrich Node] Raw LLM output: {extract_content(raw_output)[:500]}...")
            parsed = parser.parse(extract_content(raw_output))

            meta.update(parsed.model_dump())
            llm_success = True
            logger.info("[Enrich Node] ✅ Meta fields set from LLM.")
        except Exception as e:
            logger.warning(f"[Enrich Node] ⚠️ LLM enrichment failed: {e}", exc_info=True)

    # ---------- Fallback heuristic logic ----------
    if not llm_success:
        redundancy = avg_score
        scarcity = 1.0 - redundancy
        transfer = 0.8 if any(kw in mi.content.lower() for kw in ["summary", "strategy", "principle", "pattern"]) else 1.0
        importance = 0.9 if any(kw in mi.content.lower() for kw in ["error", "failure", "critical", "milestone", "stop"]) else 0.5
        relevance = 0.9 if mi.meta.get("task_id") == mi.task_id else 0.5
        entities = mi.meta.get("entities", [])
        intent = mi.meta.get("intent", "")

        meta.update({
            "redundancy": redundancy,
            "scarcity": scarcity,
            "transfer": transfer,
            "importance": importance,
            "relevance": relevance,
            "entities": entities,
            "intent": intent
        })
        logger.info("[Enrich Node] ✅ Meta fields set from fallback heuristic.")

    # Update scores
    mi.update_item_scores()
    state["perception_item"] = mi

    logger.debug(f"[Enrich Node] Final meta: {meta}")
    logger.info(f"[Enrich Node] Updated scores: "
                f"quality={mi.quality_score}, value={mi.value_score}, "
                f"relevance={mi.relevance_score}, forget={mi.forget_score}, retain={mi.retain_score}")

    return state

def optimise_prompt(ctx: PromptContext, *, template: str | None = None) -> str:  # noqa: N802
    """Convert *ctx* into a markdown prompt.

    Parameters
    ----------
    ctx
        Structured context container.
    template
        Optional higher‑level template containing the placeholder ``{prompt}`` – useful if your
        application expects an outer wrapper around the generated prompt.

    Returns
    -------
    str
        The final assembled prompt.
    """

    def _json_block(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, indent=2, default=str)

    sections: List[str] = []

    # 1️⃣ System / Profile
    if ctx.agent_profile:
        sections.append(f"### System\n{ctx.agent_profile.strip()}")

    # 2️⃣ Task context
    if ctx.task_context:
        sections.append(f"### Task Context\n{ctx.task_context.strip()}")

    # 3️⃣ User question / goal
    if ctx.question:
        sections.append(f"### Question\n{ctx.question.strip()}")

    # 4️⃣ World state snapshot
    if ctx.world_state:
        sections.append(f"### World State\n{_json_block(ctx.world_state)}")

    # 5️⃣ Memory context – rendered as bullet list
    if ctx.memory_context:
        mem_lines: List[str] = []
        for key, items in ctx.memory_context.items():
            if not items:
                continue
            truncated = items[: ctx.max_items]
            joined = "; ".join(x.replace("\n", " ") for x in truncated)
            extra = " …" if len(items) > ctx.max_items else ""
            mem_lines.append(f"- {key}: {joined}{extra}")
        if mem_lines:
            sections.append("### Memory Context\n" + "\n".join(mem_lines))

    # 6️⃣ Predicted future states
    if ctx.predicted_states:
        sections.append(f"### Predicted States\n{_json_block(ctx.predicted_states)}")

    # 7️⃣ Reasoning trace (chain‑of‑thought)
    if ctx.intermediate_steps:
        trace = "\n".join(ctx.intermediate_steps[-ctx.max_items :])
        sections.append(f"### Reasoning Trace\n{trace}")

    # 8️⃣ Tool usage history
    if ctx.tools_used:
        tool_lines = []
        for entry in ctx.tools_used[-ctx.max_items :]:
            name = entry.get("tool") or entry.get("action")
            params = entry.get("params", {})
            result = entry.get("result", entry.get("output", ""))
            tool_lines.append(f"- {name}({params}) → {result}")
        sections.append("### Tool Trace\n" + "\n".join(tool_lines))

    # 9️⃣ Output / schema instructions
    if ctx.format_instructions:
        sections.append(f"### Format Instructions\n{ctx.format_instructions.strip()}")

    # ---- Combine sections ---------------------------------------------
    prompt = "\n\n".join(sections).strip()

    # Optional outer template wrapper
    if template:
        prompt = template.format(prompt=prompt)

    # Remove any leading indentation artifacts
    return textwrap.dedent(prompt) + "\n"

def optimise_prompt_with_llm(
    ctx: PromptContext,
    llm: Any,
    *,
    template: str | None = None,
    system_instruction: str | None = None,
    max_tokens: int | None = 512,
    **llm_kwargs,
) -> str:
    """Generate a prompt from *ctx* **and** ask an LLM to rewrite/optimise it.

    This is a one‑shot convenience wrapper.  It works with any LangChain‑style LLM that exposes
    either ``invoke()`` (chat) or ``predict()`` (text) – keeping dependencies lightweight.

    Parameters
    ----------
    ctx
        Structured context container.
    llm
        A LangChain‑compatible LLM or chat model instance.
    template
        Optional outer wrapper passed to :func:`optimise_prompt`.
    system_instruction
        If provided, overrides the default system message that instructs the model how to rewrite
        the prompt.  The default asks for brevity, clarity, and preservation of semantics.
    max_tokens
        Optional hard cap for the optimiser output; forwarded to the LLM if supported.
    **llm_kwargs
        Additional keyword arguments forwarded verbatim to ``llm.invoke`` / ``llm.predict``.

    Returns
    -------
    str
        The LLM‑optimised prompt.
    """

    # First build the raw prompt deterministically
    draft_prompt = optimise_prompt(ctx, template=template)

    # Prepare messages / input according to whether the model is chat or completion‑based
    system_msg = system_instruction or (
        "You are a prompt optimiser. Rewrite the following **draft prompt** to maximise clarity, "
        "reduce unnecessary tokens, and ensure logical ordering. \n\n"  # noqa: E501
        "Return **ONLY** the improved prompt – no additional commentary."
    )

    # Decide calling convention
    if hasattr(llm, "invoke"):
        # Chat‑style model
        messages = [
            {"type": "system", "content": system_msg},
            {"type": "user", "content": draft_prompt},
        ]
        response = llm.invoke(messages, max_tokens=max_tokens, **llm_kwargs)
        content = getattr(response, "content", response)
    else:
        # Completion‑style model
        prompt_for_llm = f"{system_msg}\n\n{draft_prompt}"
        response = llm.predict(prompt_for_llm, max_tokens=max_tokens, **llm_kwargs)
        content = response

    # Final clean‑up
    return str(content).strip()

def _extract_typed_text(tool_trace: List[Dict]) -> str:
    pieces = []
    for call in tool_trace:
        params = call.get("params") or call.get("output") or call.get("return_value")
        piece =params.get("tool_input")
        pieces.append(str(piece))
    return "".join(pieces)

def _extract_target_from_prompt(prompt: str) -> str:
    import re
    quoted = re.search(r'["“](.*?)["”]', prompt)
    if quoted:
        return quoted.group(1)

    m = re.search(
        r"Type\s+the\s+string\s+(.*?)\s+and\s+return\s+the\s+document\.?$",
        prompt,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    cleaned = (
        prompt.replace("Type the string ", "", 1)
              .replace(" and return the document.", "", 1)
              .strip(" \t\r\n'\"")
    )
    return cleaned

def evaluate_typewriter_task(
    tool_trace: List[Dict],
    task_prompt: str,
) -> Tuple[bool, str, str]:
    print("tool_trace:", tool_trace)
    produced = _extract_typed_text(tool_trace)
    print("produced:", produced)
    target = _extract_target_from_prompt(task_prompt)
    print("target:", target)
    return produced == target, produced, target