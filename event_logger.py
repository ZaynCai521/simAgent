import json

from agent_config import EXPERIMENT_LOG_PATH


def write_jsonl_event(event, **fields):
    path = EXPERIMENT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": event, **fields}
    with path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
