# Ye Olde Chatbot

**Data Engineering project**

Build a Python chatbot around a pre-trained large language model (LLM). Start by turning user input into model-generated replies, then add conversation history, a system prompt, and a simple interface. In the advanced tasks, experiment with fine-tuning the chatbot to speak like a character from a Shakespearean tavern.

## Objectives

- Build a chatbot using Python and a pre-trained model.
- Explore how generation parameters and model settings affect replies.
- Implement a simple interface for chatting with the model.
- Explain how a system prompt guides the chatbot's responses.
- Experiment with custom prompts and fine-tuning to shape chatbot behaviour.

## Project structure

```text
ye-olde-chatbot/
├── chatbot.py          # Defines the Chatbot class
├── main.py             # Imports Chatbot and runs the app
└── tests/
    └── test_chatbot.py # Tests the Chatbot class
```

## Before you start

### Memory setup for WSL 2

If you use WSL 2 on Windows and need more memory for the model, you can adjust the memory limit. Microsoft documents the default limit as 50% of your total Windows RAM. [Microsoft Learn — WSL configuration](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)

1. Check how much RAM your computer has. The project brief suggests trying `3GB` on a 4 GB machine, `6GB` on an 8 GB machine, or `13GB` on a 16 GB machine. Choose a limit that leaves enough memory for Windows and the apps you have open. A 4 GB machine may struggle to run the model.
2. Open `%UserProfile%` in Windows File Explorer. Open or create `.wslconfig` in that folder, with no `.txt` extension.
3. Set `memory` under `[wsl2]`, adjusting the value for your machine. If the file already has a `[wsl2]` section, update it there.

   ```ini
   [wsl2]
   memory=6GB
   ```

4. Save your work in WSL. Run `wsl --shutdown` in PowerShell, then reopen your WSL distribution to apply the change. [Microsoft Learn — Basic commands for WSL](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)

## Project tasks

1. **Set up the project**
2. **Create a `Chatbot` class**
3. **Encode user input**
4. **Decode a response from the model**
5. **Generate replies**
6. **Add conversation history**
7. **Add a system prompt**
8. **Make a simple UI**
9. **Enable GPU support**
10. **Experiment with other models**
11. **Try TinyLlama**
12. **Advanced — Ye Olde Chatbot**
13. **Advanced — Further experimentation**