import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def load_dotenv():
    """Load simple KEY=VALUE settings from the project-local .env file."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


load_dotenv()

MESSAGE_CAPACITY = 100
SUMMARY_RATIO = 0.8
SUMMARY_MAX_TOKENS = 1200
MAX_TOOL_ROUNDS = 20
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
EXPERIMENT_LOG_PATH = PROJECT_ROOT / "outputs" / "message_summary_100_messages.jsonl"
