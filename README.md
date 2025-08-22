A modular framework for building, simulating, and evaluating intelligent agents.  
The system integrates **LangGraph + LangChain**, layered memory, world models, cognitive strategies (planning/reasoning/learning), and human-in-the-loop GUI interfaces.



## Repository Structure

```
+---api
|       app.py
|       __init__.py
|       
+---data
|       __init__.py
|       
+---docs
+---examples
|   |   demo_general_agent.py
|   |   demo_memory.py
|   |   demo_multi_agent.py
|   |   memory_gate_config.json
|   |   __init__.py
|   |   
|   +---demo_action_system
|   |       demo_action_system.py
|   |       __init__.py
|   |       
|   +---demo_cognition
|   |       demo_cognition.py
|   |       __init__.py
|   |       
|   +---demo_perception
|   |       demo_llm_agent_with_perception.py
|   |       demo_perception.py
|   |       __init__.py
|   |       
|   +---demo_profiling
|   |       demo_llm_agent_with_profiling.py
|   |       __init__.py
|   |       
|   +---demo_world_model
|   |   |   demo_world_model.py      
|   +---models
+---knowledge-base
|   +---procedure_db              
|   +---semantic_db                
|   +---stm_index
|   \---wm_checkpoints   
+---logs
|   |   agent.log
|   |   cognition.log
|   |   experiment.log
|   |   general_agent.log
|   |   logging_config.py
|   |   memory_base.log
|   |   perception.log
|   |   profiling.log
|   |   run_central_agent.log
|   |   world_model.log
|   |   __init__.py
|   +---gsm8k
|   +---MyJoghurt
|   |       agent.log
|   |       cognition.log
|   |       experiment.log
|   |       general_agent.log
|   |       memory_base.log
|   |       perception.log
|   |       profiling.log
|   |       run_central_agent.log
|   |       world_model.log
|   +---temp_langchain_benchmarks
|   |       agent.log
|   |       cognition.log
|   |       experiment.log
|   |       general_agent.log
|   |       memory_base.log
|   |       perception.log
|   |       profiling.log
|   |       run_central_agent.log
|   |       world_model.log
|   +---temp_MyJoghurt
|   |       agent.log
|   |       cognition.log
|   |       experiment.log
|   |       general_agent.log
|   |       memory_base.log
|   |       perception.log
|   |       profiling.log
|   |       run_central_agent.log
|   |       world_model.log    
+---models
|   |   __init__.py
|   +---models--sentence-transformers--all-MiniLM-L6-v2               
|   +---openhermes-mistral
|   +---phi-2
+---results
|   |   accuracy_by_trial.png
|   |   experiment_logs.jsonl
|   |   experiment_logs.jsonl.tmp
|   |   experiment_logs.parquet
|   |   gsm8k_trial_00.csv
|   |   gsm8k_trial_summary.csv
|   +---convergence
|   |   +---connect_four
|   |   |       connect_four.csv
|   |   |       psro_connect_four.png
|   |   |       
|   |   +---rock_paper_scissors
|   |   |       psrorock_paper_scissors_run.png
|   |   |       psro_rock_paper_scissors_metrics.csv
|   |   |       
|   |   \---tictactoe
|   |           psro_tictactoe.csv
|   |           psro_tictactoe.png
|   |           
|   +---gsm8k_ablation
|   |       accuracy_by_trial.png
|   |       gsm8k_trial_00.csv
|   |       gsm8k_trial_01.csv
|   |       gsm8k_trial_02.csv
|   |       gsm8k_trial_03.csv
|   |       gsm8k_trial_04.csv
|   |       gsm8k_trial_05.csv
|   |       gsm8k_trial_06.csv
|   |       gsm8k_trial_07.csv
|   |       gsm8k_trial_08.csv
|   |       gsm8k_trial_09.csv
|   |       gsm8k_trial_summary.csv
|   |       gsm8k_without_knowledge_trial_summary.csv
|   |       
|   +---gsm8k_full_stack
|   |       accuracy_by_trial.png
|   |       experiment_logs.jsonl.sync-conflict-20250806-005239-SOL7WUU.tmp
|   |       experiment_logs.jsonl.sync-conflict-20250806-012259-SOL7WUU.tmp
|   |       experiment_logs.jsonl.sync-conflict-20250806-020825-SOL7WUU.tmp
|   |       experiment_logs.jsonl.sync-conflict-20250806-051043-SOL7WUU.tmp
|   |       experiment_logs.jsonl.sync-conflict-20250806-080501-SOL7WUU.tmp
|   |       experiment_logs.jsonl.sync-conflict-20250806-090512-SOL7WUU.tmp
|   |       experiment_logs.jsonl.sync-conflict-20250806-100359-SOL7WUU.tmp
|   |       experiment_logs.jsonl.tmp
|   |       gsm8k_full_stack_trial_summary.csv
|   |       gsm8k_trial_00.csv
|   |       gsm8k_trial_01.csv
|   |       gsm8k_trial_02.csv
|   |       gsm8k_trial_03.csv
|   |       gsm8k_trial_04.csv
|   |       gsm8k_trial_05.csv
|   |       gsm8k_trial_06.csv
|   |       gsm8k_trial_07.csv
|   |       gsm8k_trial_08.csv
|   |       gsm8k_trial_09.csv
|   |       
|   +---gsm8k_temperature
|   |       experiment_logs.jsonl
|   |       experiment_logs.jsonl.tmp
|   |       experiment_logs.parquet
|   |       gsm8k_trial_00.csv
|   |       gsm8k_trial_01.csv
|   |       gsm8k_trial_02.csv
|   |       gsm8k_trial_03.csv
|   |       gsm8k_trial_04.csv
|   |       gsm8k_trial_05.csv
|   |       gsm8k_trial_06.csv
|   |       gsm8k_trial_07.csv
|   |       gsm8k_trial_08.csv
|   |       
|   +---MyJoghurt
|   |       task1.txt
|   |       task2.txt
|   |       task3.txt
|   |       
|   \---tool use
|           experiment_logs.jsonl
|           experiment_logs.parquet
|           typewriter26_gpt4o_baseline.csv
|           typewriter26_gpt4o_full_agent.csv
|           
+---scripts
|   |   clear_qdrant.py
|   |   env_prepare.bash
|   |   prepare_memory.py
|   |   run_alfworld_experiment.py
|   |   run_central_agent.py
|   |   run_central_agent_experiment.py
|   |   run_central_agent_sim.py
|   |   run_central_agent_sim_mock.py
|   |   run_gs_m8k_experiment.py
|   |   run_gs_m8k_experiment_ablation.py
|   |   run_hotpot_QA.py
|   |   run_langchain_benchmarks.py
|   |   run_langchain_benmarks_baseline.py
|   |   run_pettingzoorock_paper_scissors.py
|   |   run_pettingzoo_connect_four.py
|   |   run_pettingzoo_TicTacToe.py
|   |   run_psro_experiment.py
|   |   __init__.py       
+---src
|   |   __init__.py
|   |   
|   +---agents
|   |   |   agent_alfworld.py
|   |   |   agent_gsm8k_full_stack.py
|   |   |   agent_gsm8k_without_knowledge.py
|   |   |   agent_langchain_benchmarks_full_stack.py
|   |   |   agent_MyJoghurt.py
|   |   |   base_langgraph_agent.py
|   |   |   game_agent.py
|   |   |   game_agents.py
|   |   |   general_agent.py
|   |   |   __init__.py         
|   +---agents_modules
|   |   |   profiling.py
|   |   |   reflection_pool.py
|   |   |   __init__.py           
|   |   +---action_system
|   |   |   |   action_system_alfworld.py
|   |   |   |   action_system_base.py
|   |   |   |   action_system_sim.py
|   |   |   |   __init__.py      
|   |   +---cognition
|   |   |   |   base_strategy_controller.py
|   |   |   |   cognition_base.py
|   |   |   |   got_manager.py
|   |   |   |   learning.py
|   |   |   |   planning.py
|   |   |   |   planning_meta_strategy_controller.py
|   |   |   |   reasoning.py
|   |   |   |   reasoning_meta_strategy_controller.py
|   |   |   |   __init__.py
|   |   |   |   
|   |   |   +---prompts
|   |   |   |       prompts1.txt
|   |   |   |       prompts2.txt
|   |   |   |       prompts3.txt
|   |   |   |       __init__.py
|   |   +---memory
|   |   |   |   gate_config_manager.py
|   |   |   |   memory_base.py
|   |   |   |   memory_filter.py
|   |   |   |   memory_game.py
|   |   |   |   procedural_memory.py
|   |   |   |   semantic_memory.py
|   |   |   |   short_term_memory.py
|   |   |   |   unified_scenario_learning_memory.py
|   |   |   |   working_memory.py
|   |   |   |   __init__.py
|   |   +---perception
|   |   |   |   perception.py
|   |   |   |   perception_adapter_sim.py
|   |   |   |   perception_gui.py
|   |   |   |   __init__.py  
|   |   +---world_model
|   |   |   |   adapter.py
|   |   |   |   adapter_registry.py
|   |   |   |   correction_model.py
|   |   |   |   event_bus.py
|   |   |   |   state_model.py
|   |   |   |   transition_model.py
|   |   |   |   world_model_base.py
|   |   |   |   world_model_game.py
|   |   |   |   __init__.py
|   |   |   +---transition_model  
|   +---meta_strategy
|   |       industrial_reward_cfg.yaml
|   |       memory_gate_config.json
|   |       perception_schema_config.json
|   |       planning_meta_strategy.json
|   |       reasoning_meta_strategy.json
|   |       scenario.json
|   |       __init__.py
|   |       
|   +---prompts
|   |   |   prompt_registry.py
|   |   |   __init__.py
|   |   |   
|   |   +---agent
|   |   |       assemble_prompt_classify.yaml
|   |   |       assemble_prompt_pddl.yaml
|   |   |       assemble_prompt_plan.yaml
|   |   |       assemble_prompt_text.yaml
|   |   |       enrich_memory_prompt_v1.yaml
|   |   |       my_Joghurt_feedback_prompt.yaml
|   |   |       __init__.py
|   |   |       
|   |   +---learning
|   |   |       learning_high_level_meta_strategy_v1.yaml
|   |   |       learning_immediate_fewshot_v1.yaml
|   |   |       learning_long_term_summary_v1.yaml
|   |   |       learning_low_level_correction_payload_v1.yaml
|   |   |       learning_low_level_reflection_v1.yaml
|   |   |       learning_mid_level_failure_analysis_v1.yaml
|   |   |       __init__.py
|   |   |       
|   |   +---planning
|   |   |       got_assemble_prompt_v1.yaml
|   |   |       planning_constraint_driven_decompose_v1.yaml
|   |   |       planning_cot_decompose_v1.yaml
|   |   |       planning_fast_minimal_decompose_v1.yaml
|   |   |       planning_few_shot_decompose_v1.yaml
|   |   |       planning_GoT_decompose_v1.yaml
|   |   |       planning_least_to_most_decompose_v1.yaml
|   |   |       planning_least_to_most_decompose_v2.yaml
|   |   |       planning_self_refine_decompose_v1.yaml
|   |   |       __init__.py
|   |   |       
|   |   +---reasoning
|   |   |       reasoning_cot_prompt_v1.yaml
|   |   |       reasoning_tot_prompt_v1.yaml
|   |   |       __init__.py
|   |   |       
|   |   +---utils
|   |   |       scenario_name_generate_v1.yaml
|   |   |       scenario_similarity_determine_v1.yaml
|   |   |       __init__.py
|   |   |       
|   |   +---world_model
|   |   |       state_extraction_v1.yaml
|   |   |       state_update_v1.yaml
|   |   |       transition_extraction_v1.yaml
|   |   |       __init__.py        
|   +---schemas
|   |   |   agent_schema.py
|   |   |   context_schema.py
|   |   |   converter.py
|   |   |   learning_schema.py
|   |   |   memory_item.py
|   |   |   metrics_schema.py
|   |   |   unified.py
|   |   |   __init__.py
|   +---services
|   |       game_service.py
|   |       __init__.py
|   |       
|   +---teams
|   |   |   game_team.py
|   |   |   __init__.py
|   +---utils
|   |   |   deepseek_llm.py
|   |   |   metasolver_plugings.py
|   |   |   minilm_encoder.py
|   |   |   neo4j_store.py
|   |   |   opro_oracle.py
|   |   |   phi2_encoder.py
|   |   |   prepare_env_win.py
|   |   |   proxy.py
|   |   |   qdrant_store.py
|   |   |   reward_model.py
|   |   |   scenario_registry.py
|   |   |   shared_action_board.py
|   |   |   __init__.py          
|   |   +---agent_utils
|   |   |   |   agent_utils.py
|   |   |   |   __init__.py
|   |   +---experiment
|   |   |   |   experiment_logger.py
|   |   |   |   metrics.py
|   |   |   |   __init__.py
|   |   +---models
+---tests
|   |   conftest.py
|   |   test_omiverse.py
|   |   test_perception.py
|   |   __init__.py
|   +---test_cognition
|   |   |   test_cognition.py
|   |   |   test_learning.py
|   |   |   test_planning.py
|   |   |   test_reasoning.py
|   +---test_game
|   |   |   test_meta_solvers.py
|   |   |   test_reward_model.py
|   |   |   test_shared_action_board.py
|   |   |   __init__.py
|   +---test_memory
|   |   |   test_procedural_memory.py
|   |   |   test_scenario_learning_memory.py
|   |   |   test_semantic_memory.py
|   |   |   test_short_term_memory.py
|   |   |   test_working_memory.py
|   |   |   __init__.py
|   +---test_utils
|   |   |   test_alfworld.py
|   |   |   test_deepseek.py
|   |   |   test_langfuse.py
|   |   |   test_minilm.py
|   |   |   test_neo4j.py
|   |   |   test_openai_key.py
|   |   |   test_OpenHermes_mistral.py
|   |   |   test_phi2.py
|   |   |   test_prompt_optimizer.py
|   |   |   test_scenario_registry.py
|   |   |   test_torch.py
|   |   |   __init__.py    
|   +---test_world_model
|   |   |   test_correction_model.py
|   |   |   test_state_model.py
|   |   |   test_transition_model.py
|   |   |   test_world_model.py
|   |   |   __init__.py

```



## Backend Deployment

### Docker
```
# Download Docker Desktop:
https://www.docker.com/
```



### Langfuse

1. Download Langfuse and Depolyment
```
git clone https://github.com/langfuse/langfuse.git
cd langfuse
docker compose up
```

2. Generate an API Key

```
Open the UI → "http://localhost:3000"
Go to Project → Settings → API Keys.
Click New API Key to obtain the following:
    Public Key: pk-lf-...
    Secret Key: sk-lf-...
```



### Redis

```
docker run -d --name redis-server -p 6380:6379 redis
```



### Qdrant

```
docker pull qdrant/qdrant:latest
docker run -d --name qdrant ^
  -p 6333:6333 -p 6334:6334 ^
  -v qdrant_storage:/qdrant/storage ^
  qdrant/qdrant:latest
  
Validate: curl http://localhost:6333/
```



### `.env` file

```
# ── LLM ──
OPENAI_API_KEY=sk-KY...

# ── Neo4j ──
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...

# ── Langfuse ──
LANGFUSE_SECRET_KEY=sk...
LANGFUSE_PUBLIC_KEY=pk...
LANGFUSE_HOST="http://localhost:3000"

# ── Redis ──
REDIS_URL=redis://localhost:6380/0
# ── Qdrant ──
QDRANT_HOST=localhost
QDRANT_PORT=6333
```



### Create `.venv`

```
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pip list
```



## How to run

1. Central Agent Simulation (MyJoghurt scenario)

   Runs the **GeneralAgent** with mock action registry and GUI enabled.

   ```
   python run_central_agent_sim_mock.py
   ```

2. GSM8K Experiment

   Run GSM8K benchmark with full experiment logging.

   ```
   python run_central_agent_sim_mock.py
   ```

   With Ablation settings:

   ```
   python run_gs_m8k_experiment_ablation.py
   ```

   

3. LangChain Benchmarks

   Evaluate GPT models on **Tool Usage** tasks.

   ```
   python run_langchain_benchmarks.py
   ```

   Run baseline with GPT-4o:

   ```
   python run_langchain_benmarks_baseline.py
   ```

   

4. PettingZoo Multi-Agent Environments

   Rock–Paper–Scissors with PSRO + AlphaRank

   ```
   python run_central_agent_sim_mock.py
   ```

   Tic-Tac-Toe

   ```
   python run_pettingzoo_TicTacToe.py
   ```

   Connect Four

   ```
   python run_pettingzoo_connect_four.py
   ```

   