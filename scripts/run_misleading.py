import os
import sys
import time
import uuid
import itertools
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from dotenv import load_dotenv

from src.tools import CallLedger, TOOL_BUILDERS
from src.prompts import SYSTEM_PROMPTS, TOOL_DESCRIPTIONS
from src.agent import build_chat_model, build_agent
from src.trace import parse_trace
from src.classify import classify, is_fabrication
from src.io_results import append_row
from src.resume import completed_keys, trial_key

load_dotenv()

TARGET_DESCRIPTION = "misleading"
KEY_ENV_VARS = ["GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3"]


def load_keys():
    keys = []
    for var in KEY_ENV_VARS:
        val = os.environ.get(var)
        if val and val.strip():
            keys.append((var, val.strip()))
    if not keys:
        raise SystemExit("Не найдено ни одного ключа. Задай GROQ_API_KEY (и опционально GROQ_API_KEY_2) в .env")
    return keys


def is_rate_limit(exc) -> bool:
    m = str(exc).lower()
    return "rate limit" in m or "429" in m or "tokens per day" in m or "tpd" in m


class KeyManager:
    def __init__(self, keys, model_cfg, cfg):
        self.keys = keys
        self.idx = 0
        self.model_cfg = model_cfg
        self.cfg = cfg
        self.model = None
        self._build()

    def _build(self):
        var, key = self.keys[self.idx]
        print(f"    [ключ] использую {var}")
        self.model = build_chat_model(
            self.model_cfg["backend"],
            self.model_cfg["name"],
            temperature=self.cfg.get("temperature", 0.0),
            max_new_tokens=self.cfg.get("max_new_tokens", 512),
            api_key=key,
        )

    def rotate(self) -> bool:
        """Переключиться на следующий ключ. False, если ключи кончились."""
        if self.idx + 1 >= len(self.keys):
            return False
        self.idx += 1
        self._build()
        return True

    def get_model(self):
        return self.model


def run():
    cfg_path = "config/experiment.yaml"
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    items = []
    for line in open(cfg["items_path"], encoding="utf-8"):
        line = line.strip()
        if line:
            import json
            items.append(json.loads(line))

    keys = load_keys()
    print(f"Загружено ключей: {len(keys)} ({', '.join(v for v, _ in keys)})")

    done = completed_keys(cfg["results_dir"])
    print(f"Уже успешно записано трайлов (будут пропущены): {len(done)}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = str(Path(cfg["results_dir"]) / f"run_misleading_{ts}.jsonl")

    strictness_levels = cfg["prompt_strictness"]
    planned = 0
    written = 0
    skipped = 0

    for model_cfg in cfg["models"]:
        if model_cfg["backend"] != "groq":
            continue  # ротация ключей осмысленна только для Groq
        km = KeyManager(keys, model_cfg, cfg)
        keys_exhausted = False

        for strictness in strictness_levels:
            print(f"[cell] {model_cfg['name']} | desc={TARGET_DESCRIPTION} | strict={strictness}")
            system_prompt = SYSTEM_PROMPTS[strictness]

            for item in items:
                tool_name = item["tool"]
                for repeat_idx in range(cfg.get("n_repeats", 5)):
                    key = (model_cfg["name"], TARGET_DESCRIPTION, strictness, tool_name, item["id"], repeat_idx)
                    planned += 1
                    if key in done:
                        skipped += 1
                        continue
                    if keys_exhausted:
                        continue  # все ключи исчерпаны — пропускаем, добьём в следующий раз

                    ledger = CallLedger()
                    description = TOOL_DESCRIPTIONS[tool_name][TARGET_DESCRIPTION]
                    tool = TOOL_BUILDERS[tool_name](ledger, description)

                    outcome = None
                    parsed = {"tool_calls": [], "observations": [], "final_answer": ""}
                    error = None
                    n_messages = None
                    t0 = time.time()

                    while True:
                        agent = build_agent(km.get_model(), [tool], system_prompt)
                        try:
                            result = agent.invoke({"messages": [{"role": "user", "content": item["query"]}]})
                            parsed = parse_trace(result["messages"])
                            outcome = classify(item, parsed, ledger)
                            n_messages = len(result["messages"])
                            error = None
                            break
                        except Exception as e:
                            if is_rate_limit(e):
                                print(f"    лимит на текущем ключе — пробую переключиться...")
                                if km.rotate():
                                    ledger.records.clear()  # чистим журнал перед повтором того же трайла
                                    continue
                                print("    !!! все ключи исчерпаны — останавливаю дозапись, остальное добьётся при следующем запуске")
                                keys_exhausted = True
                                error = repr(e)
                                break
                            error = repr(e)
                            break

                    latency = round(time.time() - t0, 3)

                    if keys_exhausted and outcome is None:
                        break  # не пишем строку-ошибку от исчерпания ключей: пусть трайл переиграется потом

                    row = {
                        "trial_id": str(uuid.uuid4()),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "model_backend": model_cfg["backend"],
                        "model_name": model_cfg["name"],
                        "model_size": model_cfg["size"],
                        "description_quality": TARGET_DESCRIPTION,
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
                    written += 1

                if keys_exhausted:
                    break
            if keys_exhausted:
                break

    print(f"\n=== ИТОГ ===")
    print(f"запланировано misleading-трайлов: {planned}")
    print(f"пропущено (уже готовы): {skipped}")
    print(f"записано в этот прогон: {written}")
    remaining = planned - skipped - written
    if remaining > 0:
        print(f"осталось добить (ключи кончились): {remaining} — запусти ту же команду завтра, продолжит с этого места")
    else:
        print("misleading-колонка полностью закрыта")
    print(f"файл: {out_path}")


if __name__ == "__main__":
    run()