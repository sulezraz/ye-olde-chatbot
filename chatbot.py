from rich.pretty import pprint
from transformers import AutoModelForCausalLM, AutoTokenizer


# Load a pretrained language model and prepare text prompts for it.
class Chatbot:
    def __init__(self, model_name="microsoft/DialoGPT-small"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

    def encode_prompt(self, prompt: str):
        """Tokenize the prompt and return the model inputs as PyTorch tensors."""
        return self.tokenizer(prompt, return_tensors="pt")

bot = Chatbot()

print("\n\n--- Tokenizer ---")
pprint(bot.tokenizer, expand_all=True)

print("\n\n--- Model ---")
pprint(bot.model, expand_all=True)

encoded = bot.encode_prompt("Hello, how are you?")

print("\n--- Encode Prompt ---")
pprint(encoded, expand_all=True)

model = bot.model
print(model.config)

print(bot.model.config.architectures)