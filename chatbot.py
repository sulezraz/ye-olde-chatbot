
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


# --- Set up the chatbot ---
# Load the tokenizer and pre-trained model.
bot = Chatbot()


# --- Inspect the tokenizer ---
print("\n\n--- Tokenizer ---")
pprint(bot.tokenizer) # tokenizer converts text into token IDs.


# --- Inspect the model and its configuration ---
model = bot.model

print("\n\n--- Model ---")
pprint(model)  # Show the model's layers and components.

print("\n--- model.config ---")
pprint(model.config)  # Show settings such as vocabulary size and number of layers.

print("\n--- model.config.architectures ---")
pprint(model.config.architectures)  # Show the model class names listed in the config.


# --- Encode a sample prompt ---
encoded = bot.encode_prompt("Hello, how are you?")

# Show the token IDs that represent the prompt.
print("\n--- Encode Prompt ---")
pprint(encoded)

