from agents_modules.profiling import Profile, BasicInfo, PsychTraits, SocialRelation, CooperationStyle, RiskTolerance, CommunicationStyle
from agents.llm_agent_with_perception import LLM_Agent_WithPerception

# 创建 agent profile
profile = Profile(
    basic=BasicInfo(
        name="agent_percept_test",
        role="info_interpreter",
        capabilities=["text perception", "semantic abstraction"],
        description="Ability to understand semantics from input and structure perceived events."
    ),
    psych=PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.3,
        communication=CommunicationStyle.VERBOSE
    )
)

# Configure the perception module
perception_config = {
    "model_name": "gpt-4o",
    "temperature": 0.3,
    "schema_config_path": "agents_modules/perception_schema_config.json"
}

# Instantiate Agent
agent = LLM_Agent_WithPerception(profile=profile, perception_config=perception_config)

# Test Input
test_input = "Agent_B is moving goods from conveyor belt B1 to area C3 and a congestion occurs."

# Call perceive
print("=== AGENT DESCRIPTION ===")
print(agent.describe())

print("\\n=== PERCEPTION RESULT ===")
result = agent.perceive(test_input)
print(result)