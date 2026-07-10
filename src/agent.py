try:
    from langgraph.prebuilt import create_react_agent
except ImportError:
    from langgraph.prebuilt import create_agent as create_react_agent


def build_chat_model(backend: str, model_name: str, temperature: float = 0.0, max_new_tokens: int = 512, api_key: str = None):
    if backend == "groq":
        from langchain_groq import ChatGroq

        kwargs = {"model": model_name, "temperature": temperature, "max_tokens": max_new_tokens}
        if api_key:
            kwargs["api_key"] = api_key
        return ChatGroq(**kwargs)

    if backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

        try:
            # Прямая загрузка с HuggingFace Hub: быстро там, где HF не заблокирован
            # (например, на Google Colab). На Windows/в РФ это обычно падает по сети.
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", dtype=torch.float16)
        except Exception:
            # Фолбэк: обход блокировки HF через ModelScope (китайский CDN).
            from modelscope import snapshot_download

            model_dir = snapshot_download(model_name)
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", dtype=torch.float16)

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            return_full_text=False,
        )
        return ChatHuggingFace(llm=HuggingFacePipeline(pipeline=pipe))

    raise ValueError(f"unknown backend: {backend}")


def build_agent(chat_model, tools, system_prompt: str):
    if system_prompt:
        return create_react_agent(chat_model, tools, prompt=system_prompt)
    return create_react_agent(chat_model, tools)