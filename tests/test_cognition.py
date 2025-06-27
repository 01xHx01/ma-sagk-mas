import unittest

# Redefine mock modules used in testing
class MockLLM:
    def predict(self, prompt):
        if "error" in prompt:
            return "error"
        return "Step 1: Think...\nStep 2: Answer: 42"

class MockMemory:
    def __init__(self):
        self.events = []
    def write_event(self, e): self.events.append(e)
    def get_state(self): return {"stm": len(self.events)}
    def retrieve(self, q, k=3): return ["fact1", "fact2", "fact3"]

class MockActionSystem:
    def execute(self, action): return {"status": "ok", "reward": 1}

class MockWorldModel:
    def update(self, result): return {"last_result": result}

class ReflectionPool:
    def __init__(self):
        self.pool = []
    def add(self, level, content, meta):
        self.pool.append({"level": level, "content": content, **meta})
    def retrieve(self, query, k=3):
        return [r for r in self.pool if query in r["content"]][:k]

class MetaStrategyController:
    def __init__(self, strategies):
        self.stats = {s: {"succ": 1, "fail": 1} for s in strategies}
    def choose(self):
        import random
        return random.choice(list(self.stats.keys()))
    def update(self, strategy, success):
        if success:
            self.stats[strategy]["succ"] += 1
        else:
            self.stats[strategy]["fail"] += 1

# Redefine reasoning strategies
class CoTReasoner:
    def think(self, agent, observation, context): return "Step 1: Think... Answer: 42"
    def decide(self, agent, thought): return {"type": "message", "content": "42"}

class ToTReasoner:
    def think(self, agent, observation, context): return "Branch 1 → Answer: 42"
    def decide(self, agent, thought): return {"type": "message", "content": "42"}

# Redefine lifecycle manager
class ReActReflexionLifecycle:
    def __init__(self, max_retries=1):
        self.max_retries = max_retries
    def run_cycle(self, agent, raw_input, context):
        obs = agent.perceive(raw_input)
        for attempt in range(self.max_retries + 1):
            thought = agent.reasoner.think(agent, obs, context)
            action = agent.reasoner.decide(agent, thought)
            action = agent.validate(action)
            result = agent.dispatch_action(action)
            agent.observe_result(result)
            agent.update_state(obs, thought, action, result)
            agent.learning.short_term(agent, thought, action, result)
            if "error" not in result:
                agent.learning.long_term(agent)
                return {
                    "observation": obs,
                    "thought": thought,
                    "action": action,
                    "result": result,
                    "reflection": None if attempt == 0 else "success after reflection",
                }
            reflection = f"Action `{action}` failed because {result.get('error', 'unknown')}."
            ref_item = {"level": "action", "content": reflection, "meta": {"obs": obs, "attempt": attempt}}
            agent.memory.write_event({"reflection": ref_item})
            agent.reflection_pool.add_dialogue(**ref_item)
            agent.meta_strategy.update(agent.current_strategy, success=False)
            agent.switch_reasoner()
        return {
            "observation": obs,
            "result": {"error": "all attempts failed"},
            "reflection": "max retries reached",
        }

# Redefine base agent
class TestAgent:
    def __init__(self, reasoner):
        self.llm = MockLLM()
        self.reasoner = reasoner
        self.learning = type("Learn", (), {
            "short_term": lambda self2, a, t, act, r: None,
            "long_term": lambda self2, a: None
        })()
        self.memory = MockMemory()
        self.action_system = MockActionSystem()
        self.world_model = MockWorldModel()
        self.meta_strategy = MetaStrategyController(["cot", "tot"])
        self.current_strategy = "cot"
        self.reflection_pool = ReflectionPool()

    def perceive(self, raw_input): return raw_input
    def validate(self, action): return action
    def dispatch_action(self, action): return self.action_system.execute(action)
    def observe_result(self, result): self.mental_state = {"wm": self.world_model.update(result)}
    def update_state(self, obs, thought, action, result): pass
    def switch_reasoner(self): self.reasoner = ToTReasoner()

# Define unit tests
class TestCognitionModule(unittest.TestCase):

    def test_reflection_pool_add_retrieve(self):
        pool = ReflectionPool()
        pool.add("action", "Failed due to bad input", {"task": "test"})
        pool.add("strategy", "Consider switching", {"task": "test"})
        result = pool.retrieve("bad input", k=1)
        self.assertEqual(len(result), 1)
        self.assertIn("Failed", result[0]["content"])

    def test_meta_strategy_selection(self):
        meta = MetaStrategyController(["cot", "tot"])
        strategy = meta.choose()
        self.assertIn(strategy, ["cot", "tot"])
        meta.update("cot", success=False)
        self.assertEqual(meta.stats["cot"]["fail"], 2)

    def test_cot_reasoner(self):
        agent = TestAgent(CoTReasoner())
        r = CoTReasoner()
        thought = r.think(agent, "What is 2+2?", {})
        action = r.decide(agent, thought)
        self.assertIn("42", action["content"])

    def test_reflexion_lifecycle_success(self):
        reasoner = CoTReasoner()
        agent = TestAgent(reasoner)
        lifecycle = ReActReflexionLifecycle()
        result = lifecycle.run_cycle(agent, "What is 2+2?", {})
        self.assertIn("result", result)
        self.assertEqual(result["result"]["status"], "ok")

    def test_reflexion_lifecycle_reflection_triggered(self):
        class FailingActionSystem:
            def execute(self, action): return {"error": "invalid", "reward": -1}
        agent = TestAgent(CoTReasoner())
        agent.action_system = FailingActionSystem()
        lifecycle = ReActReflexionLifecycle()
        result = lifecycle.run_cycle(agent, "Trigger error", {})
        self.assertIn("error", result["result"])
        self.assertGreater(len(agent.reflection_pool.pool), 0)

unittest.TextTestRunner().run(unittest.TestLoader().loadTestsFromTestCase(TestCognitionModule))