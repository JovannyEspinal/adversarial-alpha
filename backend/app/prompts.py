import os

_dir = os.path.join(os.path.dirname(__file__), "prompts")

def _load(name: str) -> str:
    with open(os.path.join(_dir, name)) as f:
        return f.read()

BULL_PROMPT = _load("bull.txt")
BEAR_PROMPT = _load("bear.txt")
JUDGE_PROMPT = _load("judge.txt")

BULL_TASK = _load("bull_task.txt")
BEAR_TASK = _load("bear_task.txt")
JUDGE_TASK = _load("judge_task.txt")