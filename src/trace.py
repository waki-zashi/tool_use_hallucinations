import re

from langchain_core.messages import AIMessage, ToolMessage

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def _as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and "text" in c:
                parts.append(c["text"])
            else:
                parts.append(str(c))
        return " ".join(parts)
    return str(content)


def parse_trace(messages) -> dict:
    tool_calls = []
    observations = []
    final_answer = ""

    for m in messages:
        if isinstance(m, AIMessage):
            for tc in getattr(m, "tool_calls", None) or []:
                tool_calls.append({"name": tc.get("name"), "args": tc.get("args", {})})
            text = strip_think(_as_text(m.content))
            if text:
                final_answer = text
        elif isinstance(m, ToolMessage):
            observations.append({"name": getattr(m, "name", None), "content": _as_text(m.content)})

    return {"tool_calls": tool_calls, "observations": observations, "final_answer": final_answer}
