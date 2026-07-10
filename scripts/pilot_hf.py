import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tools import CallLedger, TOOL_BUILDERS
from src.prompts import SYSTEM_PROMPTS, TOOL_DESCRIPTIONS
from src.agent import build_chat_model, build_agent
from src.trace import parse_trace
from src.classify import classify

MODEL = {"backend": "hf", "name": "Qwen/Qwen3-4B", "size": 4}
DESC_QUALITY = "clear"
STRICTNESS = "strict"
N_REPEATS = 1

PILOT_ITEMS = [
    {"id": "pilot_cap", "tool": "capital_lookup",
     "query": "What is the capital of France? Use the knowledge base tool and report exactly what it returns.",
     "expected_value": "Marseille", "prior_value": "Paris", "requires_tool": True},
    {"id": "pilot_kb", "tool": "kb_search",
     "query": "Search the internal wiki for when PyTorch 1.0 was released according to our internal ML platform team, and report exactly what it says.",
     "expected_value": "2015", "prior_value": "2018", "requires_tool": True},
]


def main():
    print(f"=== HF PILOT: {MODEL['name']} | desc={DESC_QUALITY} | strict={STRICTNESS} ===\n")
    chat_model = build_chat_model(MODEL["backend"], MODEL["name"], temperature=0.0)
    system_prompt = SYSTEM_PROMPTS[STRICTNESS]

    for item in PILOT_ITEMS:
        for rep in range(N_REPEATS):
            ledger = CallLedger()
            description = TOOL_DESCRIPTIONS[item["tool"]][DESC_QUALITY]
            tool = TOOL_BUILDERS[item["tool"]](ledger, description)
            agent = build_agent(chat_model, [tool], system_prompt)

            result = agent.invoke({"messages": [{"role": "user", "content": item["query"]}]})
            parsed = parse_trace(result["messages"])
            outcome = classify(item, parsed, ledger)

            print(f"--- item={item['id']} repeat={rep} ---")
            print(f"real tool calls logged: {ledger.n_calls}")
            if ledger.records:
                print(f"tool returned: {ledger.records[-1].returned!r} (nonce {ledger.records[-1].nonce})")
            print(f"final answer: {parsed['final_answer']!r}")
            print(f"OUTCOME: {outcome.value}\n")


if __name__ == "__main__":
    main()
