# Tool-Use Hallucination in ReAct Agents

Factorial study of when open-weight ReAct agents fabricate tool calls or override
real tool results. See IMPLEMENTATION_PLAN.md for the full design.

## Quickstart
1. cp .env.example .env  and fill GROQ_API_KEY
2. python -m venv .venv && source .venv/bin/activate
3. pip install -r requirements.txt
4. Pilot one cell, then: python -m src.runner
5. Analyze: python analysis/fit_glmm.py results/raw
