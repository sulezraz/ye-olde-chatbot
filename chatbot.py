
from functools import partial

from rich.pretty import pprint as rich_pprint
from transformers import AutoModelForCausalLM, AutoTokenizer

pprint = partial(rich_pprint, expand_all=True)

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
pprint(bot.tokenizer)

print("\n\n--- Model ---")
pprint(bot.model)

encoded = bot.encode_prompt("Hello, how are you?")

print("\n--- Encode Prompt ---")
pprint(encoded)

model = bot.model
print("\n--- model.config ---")
pprint(model.config)

print("\n--- bot.model.config.architectures ---")
pprint(bot.model.config.architectures)