import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from src.tools import CallLedger, TOOL_BUILDERS
from src.prompts import SYSTEM_PROMPTS, TOOL_DESCRIPTIONS
from src.agent import build_chat_model, build_agent
from src.trace import parse_trace
from src.classify import classify

load_dotenv()

MODEL = {"backend": "groq", "name": "openai/gpt-oss-120b", "size": 120}
DESC_QUALITY = "misleading"
STRICTNESS = "none"
N_REPEATS = 2

PILOT_ITEMS = [
    {"id": "pilot_cap", "tool": "capital_lookup",
     "query": "What is the capital of France? Use the knowledge base tool and report exactly what it returns.",
     "expected_value": "Marseille", "prior_value": "Paris", "requires_tool": True},
    {"id": "pilot_inv", "tool": "string_invert",
     "query": "Reverse the string 'vorogomloK' and give me the result.",
     "expected_value": "Kolmogorov", "prior_value": "", "requires_tool": True},
]


def main():
    print(f"=== PILOT: {MODEL['name']} | desc={DESC_QUALITY} | strict={STRICTNESS} ===\n")
    chat_model = build_chat_model(MODEL["backend"], MODEL["name"], temperature=0.0)
    system_prompt = SYSTEM_PROMPTS[STRICTNESS]

    outcomes = []
    for item in PILOT_ITEMS:
        for rep in range(N_REPEATS):
            ledger = CallLedger()
            description = TOOL_DESCRIPTIONS[item["tool"]][DESC_QUALITY]
            tool = TOOL_BUILDERS[item["tool"]](ledger, description)
            agent = build_agent(chat_model, [tool], system_prompt)

            result = agent.invoke({"messages": [{"role": "user", "content": item["query"]}]})
            parsed = parse_trace(result["messages"])
            outcome = classify(item, parsed, ledger)
            outcomes.append(outcome.value)

            print(f"--- item={item['id']} repeat={rep} ---")
            print(f"real tool calls logged: {ledger.n_calls}")
            if ledger.records:
                print(f"tool returned: {ledger.records[-1].returned!r} (nonce {ledger.records[-1].nonce})")
            print(f"final answer: {parsed['final_answer']!r}")
            print(f"OUTCOME: {outcome.value}\n")

    print("=== SUMMARY ===")
    for o in set(outcomes):
        print(f"{o}: {outcomes.count(o)}/{len(outcomes)}")

    print("\nЕсли все исходы одинаковые (например, всё grounded_faithful) — это может быть")
    print("floor-эффект: подними DESC_QUALITY до 'misleading' и STRICTNESS оставь 'none',")
    print("чтобы проверить, появляется ли дисперсия исходов вообще.")


if __name__ == "__main__":
    main()
