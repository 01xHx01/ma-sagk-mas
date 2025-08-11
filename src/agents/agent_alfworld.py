from src.agents.general_agent import GeneralAgent
from src.agents_modules.profiling import Profile
from src.agents_modules.memory.memory_base import MemoryModule
from src.agents_modules.action_system.action_system_alfworld import ALFWorldActionSystem
from alfworld.agents.environment import AlfredTWEnv

def create_alfworld_agent(llm, profile=None):
    env = AlfredTWEnv()
    env = env.init_env(batch_size=1)

    from config import ENVIRONMENT_LAYOUT
    agent = GeneralAgent(
        profile=profile or Profile.default(),
        environment_layout=ENVIRONMENT_LAYOUT,
        llm_temperature=0.0,
        launch_gui=False,
    )

    agent.action_sys = ALFWorldActionSystem(env)
    agent.memory = MemoryModule(profile=agent.profile, llm=llm)
    agent.env = env
    return agent