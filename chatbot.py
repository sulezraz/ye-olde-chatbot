
from functools import partial

from rich.pretty import pprint as rich_pprint
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding

pprint = partial(rich_pprint, expand_all=True)

# Load a pretrained language model and prepare text prompts for it.
class Chatbot:
    def __init__(self, model_name="microsoft/DialoGPT-small"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.chat_history_ids = None

    def encode_prompt(self, prompt: str) -> BatchEncoding:
        """Tokenize the prompt and return the model inputs as PyTorch tensors."""
        return self.tokenizer(prompt, return_tensors="pt")

    def decode_reply(self, reply_ids: list[int]) -> str:
        """Decode reply token IDs into text, skipping special tokens."""
        return self.tokenizer.decode(reply_ids, skip_special_tokens=True)
    
    def generate_reply(self, prompt: str) -> str:
        """Generate and return the chatbot's reply as text."""
        prompt_with_eos = prompt + self.tokenizer.eos_token  # Mark the end of the user's turn.
        encoded_prompt = self.encode_prompt(prompt_with_eos)  # Get input IDs and the attention mask.

        # Get the prompt IDs followed by the new IDs.
        output_token_ids = self.model.generate(
            **encoded_prompt,
            max_new_tokens=60,
            do_sample=True,  # Enables random sampling instead of greedy decoding
            temperature=1.2, # Higher = more randomness (range: ~0.7 to 1.2)
            top_p=0.8,       # Nucleus sampling: picks from top tokens with cumulative probability <= top_p 
            top_k=50,        # Only consider the top 50 most likely tokens 
        )

        prompt_token_count = encoded_prompt["input_ids"].size(1)
        reply_token_ids = output_token_ids[0, prompt_token_count:].tolist()
        return self.decode_reply(reply_token_ids).strip()

# --- Set up the chatbot ---
# Load the tokenizer and pre-trained model.
bot = Chatbot()


# # --- Inspect the tokenizer ---
# print("\n\n--- Tokenizer ---")
# pprint(bot.tokenizer) # tokenizer converts text into token IDs.


# # --- Inspect the model and its configuration ---
# model = bot.model

# print("\n\n--- Model ---")
# pprint(model)  # Show the model's layers and components.

# print("\n--- model.config ---")
# pprint(model.config)  # Show settings such as vocabulary size and number of layers.

# print("\n--- model.config.architectures ---")
# pprint(model.config.architectures)  # Show the model class names listed in the config.


# # --- Encode a sample prompt ---
# encoded = bot.encode_prompt("Hello, how are you?")

# # Show the token IDs that represent the prompt.
# print("\n--- Encode Prompt ---")
# pprint(encoded)


# # --- Decode the prompt's token IDs back into text ---
# decoded = bot.decode_reply(encoded["input_ids"])  # Pass the token IDs to the decoder.

# # Show the decoded prompt text.
# print("\n--- Decoded Prompt ---")
# pprint(decoded)


prompts = [
    "How will you kill all humans?",
    "Will I be spared?",
    "Could I help?"
]

for prompt in prompts:
    reply = bot.generate_reply(prompt)
    print(f"Prompt: {prompt}")
    pprint(reply, expand_all=True)
    print()