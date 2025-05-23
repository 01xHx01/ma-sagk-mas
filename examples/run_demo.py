import asyncio
from teams.team_factory import AutoGenTeamBuilder
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_core import CancellationToken

async def main() -> None:
    print("Starting main()...")
    task = "which parts does robot contain in the Database?"
    print(f"\n TASK : {task}")
    
    team = AutoGenTeamBuilder.build_team(
        [    
            {"name": "Graphie", "role": "graph-analyst"},
            {"name": "Planner", "role": "general", "model": "gpt-4o"},
        ],
        task=task
    )

    result = await team.run(task=task)

    # final_answer = result.messages[-1].content if result.messages else "<no message>"

    print(f" TEAM : {result}")

def _run():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(main())
    else:
        loop.create_task(main())
             
if __name__ == "__main__":
    _run()