import pytest

from chatbot import Chatbot


@pytest.fixture
def default_bot():
    bot = Chatbot()
    return bot

def test_chatbot_loads_default_checkpoint_and_architecture(default_bot):
    tokenizer = default_bot.tokenizer
    model = default_bot.model
    assert tokenizer.name_or_path == "microsoft/DialoGPT-small"
    assert model.config.architectures == ["GPT2LMHeadModel"]
    assert model.config.name_or_path == "microsoft/DialoGPT-small"
