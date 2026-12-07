
from functools import partial

import torch
from rich.pretty import pprint as rich_pprint
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding

pprint = partial(rich_pprint, expand_all=True)

# Load a pretrained language model and prepare text prompts for it.
class Chatbot:
    def __init__(self, model_name="microsoft/DialoGPT-small"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.chat_history_ids = None

    def encode_prompt(self, user_prompt: str) -> BatchEncoding:
        """Tokenize the user_prompt and return the model inputs as PyTorch tensors."""
        return self.tokenizer(user_prompt, return_tensors="pt")

    def decode_reply(self, reply_ids: list[int]) -> str:
        """Decode reply token IDs into text, skipping special tokens."""
        return self.tokenizer.decode(reply_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    
    def generate_reply(self, user_prompt: str) -> str:
        """Generate a reply using the current message and any saved chat history."""
        # Add an end-of-sequence token to mark the end of the user's turn.
        prompt_with_eos = user_prompt + self.tokenizer.eos_token
        encoded_prompt = self.encode_prompt(prompt_with_eos)
        prompt_ids = encoded_prompt["input_ids"]

        # Put the chat history before the latest prompt in one token sequence.
        if self.chat_history_ids is not None:
            prompt_ids = torch.cat([self.chat_history_ids, prompt_ids], dim=1)

        # Save the full sequence: previous turns, the latest message, and the new reply.
        self.chat_history_ids = self.model.generate(
            prompt_ids,
            max_new_tokens=60,  # Generate at most 60 new tokens for this reply.
            do_sample=True,    # Sample each next token from the probability distribution.
            temperature=1.2,   # A value above 1.0 makes token selection more varied.
            top_p=0.8,         # Keep enough likely tokens to reach 80% cumulative probability.
            top_k=50,          # Consider at most the 50 most likely tokens.
        )

        # Work out how far back from the end the new reply starts.
        new_reply_count = prompt_ids.size(1) - self.chat_history_ids.size(1)
        reply_token_ids = self.chat_history_ids[0, new_reply_count:].tolist()
        return self.decode_reply(reply_token_ids).strip() # Convert the reply tokens to readable text; trim whitespace from both ends.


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


# # --- Encode a sample user_prompt ---
# encoded = bot.encode_prompt("Hello, how are you?")

# # Show the token IDs that represent the prompt.
# print("\n--- Encode user_prompt ---")
# pprint(encoded)


# # --- Decode the prompt's token IDs back into text ---
# decoded = bot.decode_reply(encoded["input_ids"])  # Pass the token IDs to the decoder.

# # Show the decoded user_prompt text.
# print("\n--- Decoded user_prompt ---")
# pprint(decoded)


prompts = [
    "What's your favourite pokemon?",
    "Where can you find it?",
    "Sorry, tell me your favourite pokemon again."
]

for user_prompt in prompts:
    reply = bot.generate_reply(user_prompt)
    print(f"\nuser_prompt: {user_prompt}")
    pprint(reply, expand_all=True)