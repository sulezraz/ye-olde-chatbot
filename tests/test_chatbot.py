import pytest

from chatbot import Chatbot


@pytest.fixture
def default_bot():
    bot = Chatbot()
    return bot

def test_tram_has_expected_id(default_bot):
    tokenizer = default_bot.tokenizer
    model = default_bot.model
    assert tokenizer.name_or_path == "microsoft/DialoGPT-small"
    assert model.config.architectures == ["GPT2LMHeadModel"]
