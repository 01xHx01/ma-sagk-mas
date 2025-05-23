import asyncio
import json
from autogen_agentchat.runner import run_chat

from teams.game_team_builder import GameTeamBuilder

if __name__ == "__main__":
    config = json.load(open("team_config.json"))
    game_description = """
    Current game scenario:
    - There are 10 raw materials in the warehouse
    - RobotArm can take materials from the warehouse and send them to LineA or LineB
    - Node1 can connect LineA and LineB to Assembler
    - Assembler is currently idle
    Please make your own strategic choices and work together to optimize system throughput.
    """

    chat = GameTeamBuilder.build_team(config, game_description)

    asyncio.run(chat.a_initiate_chat("Please make a strategic decision about the current schedule."))