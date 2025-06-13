"""
Demo: ReAct + Reflexion + MemoryModule
--------------------------------------
1. Initialize MemoryModule (including vector/graph/procedural memory)
2. Pre-write a "user's past statement" to memory
3. Define MemorySearchTool -> Use SemanticMemory to search
4. Use create_react_agent to build ReAct agent
5. Ask questions, the agent needs to call the tool to search the memory before answering
6. Let LLM reflexion the agent's [thoughts/actions/answers] and write them into memory
7. Display memory statistics and search results
"""
import os, json, time
from typing import List, Dict, Any
from dotenv import load_dotenv
load_dotenv()

# ---- Internal Dependencies ----
from agents_modules.memory.memory_base import ConfigManager, MemoryModule

# ===================================================================
# Setup
# ===================================================================
cfg_mgr = ConfigManager()                 # Default profile
memory = MemoryModule(cfg_mgr)

# Pre-write a piece of "user past information"
# into long-term memory (semantic + scenario)
memory.write_event({
    "type": "interaction",
    "payload": {
        "speaker": "user",
        "utterance": "LangChain's ConversationSummaryMemory will automatically "
                     "summarize the conversation history using LLM.",
    },
    "ts": time.time()
})

# ========== LangChain Tool ==========
from langchain.tools import Tool
def semantic_search_tool(query: str) -> str:
    """Call MemoryModule's SemanticMemory to retrieve and return the text string"""
    hits: List[str] = memory.retrieve_semantic(query, k=3)
    return "\n".join(hits) if hits else "NO_HITS"

MemorySearchTool = Tool(
    name="MemorySearch",
    func=semantic_search_tool,
    description="Retrieve relevant information from the agent's long-term semantic "
                "memory. The input should be a natural language query."
)

# ========== ReAct Agent ==========
from langchain_openai import ChatOpenAI
from langchain.agents.react.agent import create_react_agent
from langchain.agents import AgentExecutor
from langchain_core.prompts import PromptTemplate

tools = [MemorySearchTool]

template = """
Answer the following questions as best you can. 
You have access to the following tools:

{tools}

Use the following format:

Question: {input}
Thought: you should always think about what to do
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer

Begin!

Question: {input}
{agent_scratchpad}
"""
prompt = PromptTemplate.from_template(template)

api_key = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

react_agent = create_react_agent(
    llm=llm,
    tools=[MemorySearchTool],
    prompt=prompt,
    stop_sequence=True
)
agent_executor = AgentExecutor.from_agent_and_tools(
    agent=react_agent,
    tools=[MemorySearchTool],
    verbose=True,               # Print ReAct ideas & tool call details
    return_intermediate_steps=True
)

# ===================================================================
# Run
# ===================================================================

# ========== First Conversation (ReAct) ==========
USER_Q = "Summarize the LangChain memory summary method I mentioned earlier."

first_answer: Dict[str, Any] = agent_executor.invoke({"input": USER_Q})

print("\n=== Agent's first answer ===")
print(first_answer["output"])

# Recording to STM / LTM
def serialize_intermediate_steps(steps):
    serialized = []
    for action_obj, observation in steps:
        serialized.append({
            "tool": getattr(action_obj, "tool", None),
            "tool_input": getattr(action_obj, "tool_input", None),
            "log": getattr(action_obj, "log", ""),
            "observation": observation,
        })
    return serialized

memory.write_event({
    "type": "agent_answer",
    "payload": {
        "question": USER_Q,
        "answer": first_answer["output"],
        "scratchpad": serialize_intermediate_steps(first_answer["intermediate_steps"]),  # ReAct 轨迹
    },
    "ts": time.time()
})

# ========== Reflexion ==========
def serialize_steps_for_reflection(steps):
    """Convert intermediate_steps to structured serializable content"""
    serialized = []
    for action_obj, observation in steps:
        serialized.append({
            "tool": getattr(action_obj, "tool", None),
            "input": str(getattr(action_obj, "tool_input", "")),
            "log": getattr(action_obj, "log", ""),
            "observation": observation,
        })
    return serialized

serialized_steps = serialize_steps_for_reflection(first_answer["intermediate_steps"])
reflection_prompt = f"""
You are a self-reflective AI.
Here is the complete trajectory of the task you just solved 
(thinking -> tool call -> observation -> final answer):

{json.dumps(serialized_steps, ensure_ascii=False, indent=2)}

Please:
1. Briefly evaluate the advantages and disadvantages of this solution
2. Give suggestions for improvement (no less than one sentence)

Output JSON：
{{"critique": "...", "suggestion": "..."}}
"""

reflection_json = llm.invoke(reflection_prompt).content.strip()
try:
    reflection = json.loads(reflection_json)
except Exception:
    reflection = {"critique": "LLM parsing failed", "suggestion": ""}

print("\n=== Reflexion Result ===")
print(reflection)

# Write reflections into memory
memory.write_event({
    "type": "reflection",
    "payload": {
        "level": "meta",
        "task_type": "qa_memory",
        **reflection
    },
    "ts": time.time()
})

# ========== Second conversation (improved) ==========
print("\n=== Agent's second answer (using reflective memory) ===")
second_answer = agent_executor.invoke({"input": USER_Q})
print(second_answer["output"])

# ========== Internal status check ==========
print("\n=== Memory Status ===")
print(memory.get_state())
memory.save()
print("\n=== Latest semantic memory retrieval (query='LangChain summary') ===")
print(memory.retrieve_semantic("LangChain Summary"))