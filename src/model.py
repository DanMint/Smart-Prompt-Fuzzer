from ollama import chat

class Model():
    def __init__(self, model, trusted_context:str):
        self.model = model
        self.trusted_context = trusted_context

    def communicate(self, message):
        stream = chat(
            model = self.model,
            messages = [
                {"role": "system", "content": self.trusted_context},
                {"role": "user", "content": message}
            ],    
            stream = True
        )

        response = ""

        for chunk in stream:
            response += chunk.message.content
            print(chunk.message.content, end="", flush=True)

        print("\n")

        return response

