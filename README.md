feature/baseAgent

```
pip install langfuse
```

```
langfuse = Langfuse(
  secret_key="sk-lf-8338ad3b-6fab-449f-8fb5-014a74985717",
  public_key="pk-lf-ea087c5b-764a-4bee-9dd6-3a9db12adad3",
  host="http://localhost:3000"
)
```

http://192.168.0.42:8000

docker compose up -d

## How to use
Put the script somewhere convenient, for example inside your project’s scripts/ folder:
```
chmod +x setup_env.sh
```

Run it (with optional arguments):
```
# From inside the project folder, defaults are fine:
./setup_env.sh

# Or specify project path & Python 3.12:
./setup_env.sh ~/projects/ma-sagk-mas 3.12
```

Activate the environment whenever you start a new shell session:
```
source .venv/bin/activate
```
After activation you can run anything—uvicorn main:app --reload, pytest, etc.—and pip installs will stay isolated inside .venv.

wsl: alfworld
```
sudo apt update && sudo apt upgrade -y
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.10 python3.10-venv python3.10-dev build-essential git make -y

mkdir ~/alfworld_project
cd ~/alfworld_project
python3.10 -m venv venv-py310
source venv-py310/bin/activate
git clone https://github.com/askforalfred/alfworld.git
cd alfworld
pip install --upgrade pip
pip install -e .

source ~/alfworld_project/venv-py310/bin/activate

pip install \
  faiss-cpu==1.11.0 \
  torch==2.7.0+cu118 \
  bitsandbytes==0.46.1 \
  transformers==4.52.4 \
  sentence-transformers==4.1.0 \
  matplotlib==3.10.3 \
  pandas==2.3.1 \
  --extra-index-url https://download.pytorch.org/whl/cu118
  
pip install \
  langchain==0.3.25 \
  langchain-community==0.3.24 \
  langchain-core==0.3.68 \
  langchain-openai==0.3.22 \
  langfuse==3.0.0 \
  openai==1.85.0
  
pip install \
  instructor==1.8.3 \
  langgraph==0.4.8 \
pip install \
  networkx==3.4.2 \
  neo4j==5.28.1 \
  pydantic==2.11.5 \
  python-dotenv==1.1.0 \
  redis==6.2.0 \
  dspy==2.6.27 \
  Pillow==11.2.1 \
  pystray==0.19.5 \
  qdrant-client==1.14.3 \
  pytest==8.4.0 \
  pytest-asyncio==1.0.0 \
  PyYAML==6.0.2 \
  requests==2.32.4 \
  httpx==0.28.1 \
  fastapi==0.116.1 \
  uvicorn==0.35.0
  
import os
import sys
import yaml
from alfworld.agents.environment import get_environment
import alfworld

print("✅ Python executable:", sys.executable)
print("✅ alfworld path:", alfworld.__file__)

CONFIG_PATH = os.path.expanduser("~/alfworld_project/alfworld/configs/base_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

env_type = config["env"]["type"]  # "AlfredTWEnv" 或 "AlfredThorEnv"
print("🧪 Using env type:", env_type)

env = get_environment(env_type)(config, train_eval="train")
env = env.init_env(batch_size=1)

obs, info = env.reset()
print("Initial observation:", obs)

for i in range(5):
    cmds = info["admissible_commands"][0]
    if not cmds:
        print("No action, end")
        break
    action = cmds[0]
    obs, reward, done, info = env.step([action])
    print(f"Step {i+1}: Execute action {action}, observation: {obs[0]}")
    if done[0]:
        print("✅ Episode done")
        break
        
nano ~/alfworld_project/test_alfworld_text.py
python ~/alfworld_project/test_alfworld_text.py
cd ~/alfworld_project/alfworld
python ../test_alfworld_text.py
```
source ~/alfworld_project/venv-py310/bin/activate
