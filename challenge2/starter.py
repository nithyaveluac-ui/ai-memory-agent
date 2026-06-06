# ============================================================
# Challenge 2 — Tools Agent
# Strands SDK + Ollama llama3.2:3b
# Tools: Calculator | Weather | Age Calculator
# ============================================================

from datetime import date                        # needed for age calculator
from strands import Agent, tool                  # Agent = AI brain, @tool = registers a function as a tool
from strands.models.ollama import OllamaModel    # adapter for local Ollama models


# ================================================================
# TOOL 1 — Calculator
# ================================================================
# @tool tells Strands "this function is a tool the agent can call".
# The docstring is what the agent reads to decide WHEN to use it —
# so write it clearly, like instructions to the model.

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for any arithmetic: addition, subtraction,
    multiplication, division, powers, percentages, etc.
    Examples: '2 + 2', '100 / 4', '15 * 7', '2 ** 10', '(5 + 3) * 2'
    """
    try:
        # eval() computes the math string.
        # Passing empty dicts blocks access to built-ins for safety.
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result of '{expression}' = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {str(e)}"


# ================================================================
# TOOL 2 — Weather (simulated)
# ================================================================
# A real version would call the OpenWeatherMap API.
# We simulate it here so no API key is needed.
# Swap the weather_data dict with a real API call whenever you like.

@tool
def get_weather(city: str) -> str:
    """
    Get the current weather for a given city.
    Use this whenever the user asks about weather, temperature,
    conditions, or climate in any city.
    Supported cities: London, Paris, New York, Tokyo, Sydney,
    Mumbai, Berlin, Dubai.
    """
    weather_data = {
        "london":   {"temp": "15°C", "condition": "Cloudy",        "humidity": "78%"},
        "paris":    {"temp": "18°C", "condition": "Sunny",          "humidity": "65%"},
        "new york": {"temp": "22°C", "condition": "Partly Cloudy",  "humidity": "70%"},
        "tokyo":    {"temp": "25°C", "condition": "Clear",          "humidity": "60%"},
        "sydney":   {"temp": "20°C", "condition": "Windy",          "humidity": "72%"},
        "mumbai":   {"temp": "32°C", "condition": "Humid",          "humidity": "85%"},
        "berlin":   {"temp": "12°C", "condition": "Rainy",          "humidity": "80%"},
        "dubai":    {"temp": "38°C", "condition": "Sunny",          "humidity": "45%"},
    }

    key = city.lower().strip()

    if key in weather_data:
        w = weather_data[key]
        return (
            f"Weather in {city.title()}:\n"
            f"  Temperature : {w['temp']}\n"
            f"  Condition   : {w['condition']}\n"
            f"  Humidity    : {w['humidity']}"
        )
    else:
        return (
            f"No weather data found for '{city}'.\n"
            f"Try one of: London, Paris, New York, Tokyo, "
            f"Sydney, Mumbai, Berlin, Dubai."
        )


# ================================================================
# TOOL 3 — Age Calculator
# ================================================================
# Given a birth year, returns the person's current age.
# Uses Python's date.today() so it's always accurate.

@tool
def calculate_age(birth_year: int) -> str:
    """
    Calculate a person's current age from their birth year.
    Use this when the user asks how old someone is, or wants
    to know the age of a person born in a specific year.
    Example: birth_year = 1990
    """
    current_year = date.today().year

    if birth_year > current_year:
        return f"Birth year {birth_year} is in the future. Please enter a valid year."

    if birth_year < 1900:
        return f"Birth year {birth_year} is too far back. Please enter a year after 1900."

    age = current_year - birth_year
    return f"Someone born in {birth_year} is {age} years old in {current_year}."


# ================================================================
# Model setup — point to local Ollama
# ================================================================

model = OllamaModel(
    model_id="llama3.2:3b",      # must match `ollama list` exactly
    host="http://localhost:11434", # default Ollama port
)


# ================================================================
# Agent setup — wire in all three tools
# ================================================================

agent = Agent(
    model=model,
    # Pass all tools as a list — Strands reads the docstrings and
    # automatically picks the right tool for each question.
    tools=[calculator, get_weather, calculate_age],
    system_prompt=(
        "You are a helpful assistant with access to three tools:\n"
        "1. calculator    — evaluate any math expression\n"
        "2. get_weather   — get weather for a city\n"
        "3. calculate_age — calculate age from a birth year\n\n"
        "Always use the correct tool when the question involves "
        "math, weather, or age. Never guess — use the tools."
    ),
)


# ================================================================
# Interactive chat loop
# ================================================================

if __name__ == "__main__":
    print("=" * 56)
    print("  Challenge 2 — Tools Agent (Strands + Ollama)")
    print("  Tools: Calculator | Weather | Age Calculator")
    print("=" * 56)
    print("\nTry asking:")
    print("  • What is 128 * 37?")
    print("  • What is the weather in Tokyo?")
    print("  • How old is someone born in 1992?")
    print("\nType 'exit' or 'quit' to stop.")
    print("-" * 56 + "\n")

    while True:
        # Read user input from the terminal
        user_input = input("You: ").strip()

        # Exit the loop cleanly
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        # Ignore blank lines
        if not user_input:
            continue

        # Hand the message to the agent.
        # Strands decides which tool(s) to call, calls them,
        # and returns a final natural-language response.
        response = agent(user_input)

        print(f"\nAgent: {response}\n")
        print("-" * 56)
