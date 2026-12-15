from src.llm import ollama_chat

class Model:
    def __init__(self, model, trusted_context, chat_fn=None):
        self.model = model
        self.trusted_context = trusted_context
        self.chat = chat_fn or ollama_chat

    def communicate(self, message, seed=None):
        options = {"temperature": 0}

        if seed is not None:
            options["seed"] = seed

        response = self.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self.trusted_context},
                {"role": "user", "content": message}
            ],
            options=options,
            stream=False
        )
        
        return response.message.content or ""
