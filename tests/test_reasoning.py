from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from agents_modules.cognition_utils.reasoning import (
    DSPyCoTReasoner,
    DSPyReActReasoner,
    DSPyVerifyReasoner,
    DSPyBestOfNReasoner,
    DSPyMultiChainCompareReasoner,
)
from agents_modules.cognition_base import CognitionModule
import pandas as pd
import dspy
import os
import pandas as pd

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise EnvironmentError("OPENAI_API_KEY not found in .env file.")

# Setting up the DSPy model    
dspy.settings.configure(
    default_model=dspy.LM(model="gpt-4o", api_key=api_key)
)

# Define a dummy CognitionModule to test reasoners
class DummyCognition(CognitionModule):
    def __init__(self):
        super().__init__(llm=ChatOpenAI(model_name="gpt-4o"))

# Initialize cognition module and input
cognition = DummyCognition()
test_input = "What are the benefits of reinforcement learning?"

# Reasoner test suite
reasoners = {
    # "DSPy-CoT": DSPyCoTReasoner(),
    # "DSPy-ReAct": DSPyReActReasoner(),
    # "DSPy-Verify": DSPyVerifyReasoner(),
    # "DSPy-BestOfN": DSPyBestOfNReasoner(),
    "DSPy-CoTHint": DSPyCoTHintReasoner(),
    # "DSPy-MultiChain": DSPyMultiChainCompareReasoner(),
}

results = {}
for name, reasoner in reasoners.items():
    try:
        thought = reasoner.think(cognition, test_input, context={})
        decision = reasoner.decide(cognition, thought)
        results[name] = {"thought": thought, "decision": decision}
    except Exception as e:
        results[name] = {"error": str(e)}

# Display results in table
df = pd.DataFrame(results).T
print("\n=== Reasoner Test Results ===")
print(df.to_string())
