def ollama_chat(**kwargs):
    # Lazy import permits deterministic tests without Ollama installed.
    from ollama import chat
    return chat(**kwargs)
