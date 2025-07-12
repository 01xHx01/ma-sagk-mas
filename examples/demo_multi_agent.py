"""
@File: demo_multi_agent.py
@Author: 10045
@Date: 2025/6/17
@Description : Brief description of this module's purpose.
"""


# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import asyncio
import contextlib

# ========== Internal Application Modules ==========
from run_central_agent import run_central_agent

# ===================================================================
#                             MAIN
# ===================================================================
async def secondary_agent_simulator(central, delay: float = 2.0):
    """Pretend to be an external agent sending a message after *delay* seconds."""
    await asyncio.sleep(delay)
    await central.input_queue.put(
        {
            "input": (
                "Detected new bottle batch with barcode LEFT. "
                "Please route to left buffer (Z5) and check alignment after sorting."
            )
        }
    )
    print("[SecondaryAgent] message sent ✓")

async def main():
    # 1️⃣ start central agent and its consumer
    central, consumer_task = await run_central_agent(start_gui=True)

    # 2️⃣ launch a mock secondary agent
    asyncio.create_task(secondary_agent_simulator(central))

    try:
        # keep the loop alive long enough for manual GUI testing
        await consumer_task
    finally:
        await central.input_queue.join()

if __name__ == "__main__":
    # demo user input:
    # Line 3 reports a vibration spike at 12 mm/s, exceeding the normal threshold of 8 mm/s.
    # Current downtime 20%.
    asyncio.run(main())
