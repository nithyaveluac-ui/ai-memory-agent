# ============================================================
# Challenge 1 - Simple AI Agent using Strands SDK + Ollama
# ============================================================

# Import the Agent class from the Strands SDK.
# Agent is the core object that manages the full conversation loop —
# it sends your message to the model and returns the response.
from strands import Agent

# Import OllamaModel — the Strands adapter for locally-running Ollama models.
# This tells Strands to use your local Ollama server instead of a cloud API
# like AWS Bedrock or OpenAI.
from strands.models.ollama import OllamaModel


# ---------------------------------------------------------------
# STEP 1: Configure the model
# ---------------------------------------------------------------

# Create an OllamaModel object.
#   model_id : exact model name you pulled with `ollama pull llama3.2:3b`
#   host     : URL where Ollama is listening (default port is 11434)
model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)


# ---------------------------------------------------------------
# STEP 2: Create the agent
# ---------------------------------------------------------------

# Pass the model to Agent.
# system_prompt is a hidden instruction the model always reads first.
# It shapes the agent's personality and how it responds.
agent = Agent(
    model=model,
    system_prompt=(
        "You are a helpful assistant. "
        "Answer questions clearly and concisely."
    ),
)


# ---------------------------------------------------------------
# STEP 3: Run the chat loop
# ---------------------------------------------------------------

# `if __name__ == "__main__":` is a Python safety guard.
# Everything inside only runs when you execute THIS file directly.
# It won't run accidentally if another script imports this file.
if __name__ == "__main__":
    print("=== Simple AI Agent — Strands + Ollama llama3.2:3b ===")
    print("Type 'exit' or 'quit' to stop.\n")

    # Loop forever until the user decides to quit.
    while True:

        # Read a line of text from the user in the terminal.
        # .strip() removes any accidental leading/trailing whitespace.
        user_input = input("You: ").strip()

        # If the user types 'exit' or 'quit', end the program cleanly.
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        # Skip blank lines — no point sending an empty message to the model.
        if not user_input:
            continue

        # Send the user's message to the agent.
        # Strands handles all the model communication behind the scenes
        # and returns the final text response.
        response = agent(user_input)

        # Print the agent's reply.
        print(f"\nAgent: {response}\n")
