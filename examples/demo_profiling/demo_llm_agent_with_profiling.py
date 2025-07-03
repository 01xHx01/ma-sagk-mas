from agents_modules.profiling import Profile, BasicInfo, PsychTraits, SocialRelation, CooperationStyle, RiskTolerance, CommunicationStyle
from agents.llm_agent_with_profiling import ProfilingOnlyLLMAgent

# Build profile
profile = Profile(
    basic=BasicInfo(
        name="agent_profiling_test",
        role="diagnostic_expert",
        capabilities=["error analysis", "system evaluation"],
        description="Expert in identifying system failures and performance bottlenecks."
    ),
    psych=PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.LOW,
        exploration_rate=0.1,
        communication=CommunicationStyle.FORMAL
    )
)

# Creating an agent instance
agent = ProfilingOnlyLLMAgent(profile)

# Print character portrait description
print("=== AGENT DESCRIPTION ===")
print(agent.describe())