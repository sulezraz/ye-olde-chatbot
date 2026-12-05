import pytest

from chatbot import Chatbot


# --- TEST FIXTURE ---
@pytest.fixture
def default_bot():
    bot = Chatbot()  # Create a fresh chatbot for each test that requests it.
    return bot


# --- CONSTRUCTION AND DEFAULT MODEL ---
def test_default_bot(default_bot):
    assert isinstance(default_bot, Chatbot)  # Check that the fixture created a Chatbot.

def test_chatbot_loads_default_checkpoint_and_architecture(default_bot):
    tokenizer = default_bot.tokenizer
    model = default_bot.model
    assert tokenizer.name_or_path == "microsoft/DialoGPT-small"     # Check the tokenizer checkpoint.
    assert model.config.architectures == ["GPT2LMHeadModel"]       # Check the architecture listed in the config.
    assert model.config.name_or_path == "microsoft/DialoGPT-small"  # Check the model checkpoint.


# --- PROMPT ENCODING ---
def test_encode_prompt_returns_token_ids_and_attention_mask(default_bot):
    encoded = default_bot.encode_prompt("Hello, how are you?")
    assert "input_ids" in encoded
    assert "attention_mask" in encoded
    assert encoded["input_ids"].shape == (1, 6)       # One prompt, six tokens.
    assert encoded["attention_mask"].shape == (1, 6)  # One mask value per token.


# --- PROMPT DECODING ---
def test_decode_reply_returns_original_text(default_bot):
    prompt = "Hello, how are you?"
    encoded = default_bot.encode_prompt(prompt)
    decoded = default_bot.decode_reply(encoded["input_ids"])
    assert decoded == [prompt]