import json
from pathlib import Path


def trial_key(row: dict) -> tuple:
    return (
        row.get("model_name"),
        row.get("description_quality"),
        row.get("prompt_strictness"),
        row.get("tool_name"),
        row.get("item_id"),
        row.get("repeat_idx"),
    )


def completed_keys(results_dir: str) -> set:
    """Множество ключей трайлов, которые УЖЕ успешно записаны (outcome != error).
    Ошибочные трайлы намеренно не считаются завершёнными — их нужно переиграть."""
    done = set()
    d = Path(results_dir)
    if not d.exists():
        return done
    for p in d.glob("*.jsonl"):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("outcome") and row.get("outcome") != "error":
                    done.add(trial_key(row))
    return done