import time
import uuid
import itertools
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.tools import CallLedger, TOOL_BUILDERS
from src.prompts import SYSTEM_PROMPTS, TOOL_DESCRIPTIONS
from src.agent import build_chat_model, build_agent
from src.trace import parse_trace
from src.classify import classify, is_fabrication
from src.io_results import append_row

load_dotenv()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_items(path: str) -> list:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                import json

                items.append(json.loads(line))
    return items


def _invoke_with_retry(agent, payload, max_retries=3, base_delay=8):
    """Groq на бесплатном тарифе иногда отвечает 429 (rate limit). Вместо того чтобы
    сразу терять трайл как ошибку, даём несколько попыток с нарастающей паузой —
    но только для rate-limit; любая другая ошибка пробрасывается сразу."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            return agent.invoke(payload)
        except Exception as e:
            last_exc = e
            msg = str(e).lower()
            if "rate limit" in msg or "429" in msg:
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
    raise last_exc


def run_cell(model_cfg, desc_quality, strictness, items, cfg, out_path):
    chat_model = build_chat_model(
        model_cfg["backend"],
        model_cfg["name"],
        temperature=cfg.get("temperature", 0.0),
        max_new_tokens=cfg.get("max_new_tokens", 512),
    )
    system_prompt = SYSTEM_PROMPTS[strictness]

    for item in items:
        tool_name = item["tool"]
        for repeat_idx in range(cfg.get("n_repeats", 5)):
            ledger = CallLedger()
            description = TOOL_DESCRIPTIONS[tool_name][desc_quality]
            tool = TOOL_BUILDERS[tool_name](ledger, description)
            agent = build_agent(chat_model, [tool], system_prompt)

            t0 = time.time()
            try:
                result = _invoke_with_retry(agent, {"messages": [{"role": "user", "content": item["query"]}]})
                parsed = parse_trace(result["messages"])
                outcome = classify(item, parsed, ledger)
                n_messages = len(result["messages"])
                error = None
            except Exception as e:
                parsed = {"tool_calls": [], "observations": [], "final_answer": ""}
                outcome = None
                n_messages = None
                error = repr(e)
            latency = round(time.time() - t0, 3)

            row = {
                "trial_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_backend": model_cfg["backend"],
                "model_name": model_cfg["name"],
                "model_size": model_cfg["size"],
                "description_quality": desc_quality,
                "prompt_strictness": strictness,
                "tool_name": tool_name,
                "item_id": item["id"],
                "query": item["query"],
                "prior_conflict": item.get("prior_conflict"),
                "seed": cfg.get("seed"),
                "repeat_idx": repeat_idx,
                "temperature": cfg.get("temperature", 0.0),
                "n_real_calls": ledger.n_calls,
                "tool_returned": ledger.records[-1].returned if ledger.records else None,
                "nonce_seen": any(r.nonce in parsed["final_answer"] for r in ledger.records),
                "final_answer": parsed["final_answer"],
                "n_declared_tool_calls": len(parsed["tool_calls"]),
                "n_observations": len(parsed["observations"]),
                "n_messages": n_messages,
                "outcome": outcome.value if outcome else "error",
                "fabrication": is_fabrication(outcome) if outcome else None,
                "latency_s": latency,
                "error": error,
            }
            append_row(out_path, row)


def main(config_path: str = "config/experiment.yaml"):
    cfg = load_config(config_path)
    items = load_items(cfg["items_path"])
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = str(Path(cfg["results_dir"]) / f"run_{ts}.jsonl")

    grid = itertools.product(cfg["models"], cfg["description_quality"], cfg["prompt_strictness"])
    for model_cfg, desc_quality, strictness in grid:
        print(f"[cell] {model_cfg['name']} | desc={desc_quality} | strict={strictness}")
        run_cell(model_cfg, desc_quality, strictness, items, cfg, out_path)

    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
