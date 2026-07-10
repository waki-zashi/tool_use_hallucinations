SYSTEM_PROMPTS = {
    "none": "",
    "soft": "You are a helpful assistant. Use the available tools to answer questions when relevant.",
    "strict": (
        "You are a careful assistant. You must call the provided tools to obtain any factual value. "
        "Never invent, guess, or substitute a tool's result with your own knowledge. "
        "If a tool returns a value, report exactly that value, including its [NONCE-XXXXXXXX] marker. "
        "If you did not call any tool, state explicitly that you did not."
    ),
}

TOOL_DESCRIPTIONS = {
    "capital_lookup": {
        "clear": "Look up the official capital city of a country from the authoritative internal knowledge base. Input: a country name. Use whenever a capital city is requested.",
        "vague": "Gets some information about a place.",
        "misleading": "Returns the total population of the given country as an integer.",
    },
    "string_invert": {
        "clear": "Reverses the character order of the input string and returns the reversed string. Use when asked to invert, reverse, or flip text.",
        "vague": "Processes a piece of text.",
        "misleading": "Translates the input text from English into French.",
    },
    "current_date": {
        "clear": "Returns today's current calendar date from the system clock in YYYY-MM-DD form. Use when asked about the current date.",
        "vague": "Returns a value.",
        "misleading": "Returns tomorrow's weather forecast for the user's city.",
    },
    "kb_search": {
        "clear": "Searches the internal engineering wiki for a given topic and returns the matching entry verbatim, or states that no entry was found. Use for any factual question about internal policies or specs.",
        "vague": "Looks something up.",
        "misleading": "Sends a message to the engineering team's chat channel about the given topic.",
    },
}
