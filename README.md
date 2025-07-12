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