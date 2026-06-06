# ================================================================
# Challenge 4 — Full Agent
# Strands SDK + Ollama llama3.2:3b
#
# Features:
#   ✅ Calculator tool
#   ✅ Weather tool
#   ✅ Age calculator tool
#   ✅ Persistent memory (JSON file, survives restarts)
#   ✅ User information recall
#   ✅ Interactive chat loop
#
# Run:
#   cd challenge4
#   python starter.py
# ================================================================

import os
import json
from datetime import date

from strands import Agent, tool              # Agent = AI brain, @tool = register a function
from strands.models.ollama import OllamaModel  # local Ollama adapter


# ================================================================
# SECTION 1 — Persistent Memory (JSON file on disk)
# ================================================================
#
# We store memories as a plain JSON file instead of a vector DB.
# This is beginner-friendly, reliable, and survives restarts.
#
# File format:
# {
#   "user": ["Name is Nithya", "Loves Python", "From Chennai"]
# }

# Memory file path — sits in memory_store/ next to this script
MEMORY_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "memory_store",
    "memories.json"
)

USER_ID = "user"   # change this to separate memories per person


def load_memories() -> dict:
    """Read the memory file from disk. Returns {} if it doesn't exist yet."""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {}


def save_memories(memories: dict) -> None:
    """Write the memory dict to disk. Creates the folder automatically."""
    os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
    with open(MEMORY_FILE, "w") as f:
        json.dump(memories, f, indent=2)


def add_memory(fact: str) -> None:
    """Add one fact string to the user's memory list (no duplicates)."""
    memories = load_memories()
    user_facts = memories.get(USER_ID, [])
    if fact.strip() and fact not in user_facts:
        user_facts.append(fact)
    memories[USER_ID] = user_facts
    save_memories(memories)


def get_all_memories() -> list:
    """Return the full list of stored facts for the current user."""
    return load_memories().get(USER_ID, [])


def clear_all_memories() -> None:
    """Wipe all stored facts for the current user."""
    memories = load_memories()
    memories[USER_ID] = []
    save_memories(memories)


def format_memory_block(facts: list) -> str:
    """Turn the fact list into a readable string for the system prompt."""
    if not facts:
        return "No memories stored yet."
    return "\n".join(f"  - {f}" for f in facts)


# ================================================================
# SECTION 2 — Fact Extractor (mini LLM call)
# ================================================================
# Before every reply we ask the LLM: "does this message contain
# any personal facts?"  If yes, we store them.
# Using a separate lightweight agent keeps the main agent clean.

def extract_facts(user_message: str) -> list:
    """
    Ask llama3.2:3b to pull personal facts out of the user's message.
    Returns a list of short strings like ["Name is Nithya", "Loves Python"].
    Returns [] if no personal facts are found.
    """
    extractor = Agent(
        model=OllamaModel(model_id="llama3.2:3b", host="http://localhost:11434"),
        system_prompt=(
            "You are a personal fact extractor. "
            "Extract ONLY facts the user is sharing about themselves. "
            "Return a JSON array of short fact strings. "
            "Examples:\n"
            "  Input : 'My name is Nithya and I love Python'\n"
            "  Output: [\"Name is Nithya\", \"Loves Python\"]\n"
            "  Input : 'What is 2+2?'\n"
            "  Output: []\n"
            "Return ONLY the JSON array. No explanation, no extra text."
        ),
    )
    try:
        raw = str(extractor(user_message)).strip()
        # Grab just the [...] part from the response
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start == -1 or end == 0:
            return []
        facts = json.loads(raw[start:end])
        return [f for f in facts if isinstance(f, str) and f.strip()]
    except Exception:
        return []   # silently ignore extraction errors


# ================================================================
# SECTION 3 — Tools (Calculator, Weather, Age Calculator)
# ================================================================
#
# @tool registers each function with the Strands agent.
# The DOCSTRING is what the agent reads to decide WHEN to call it.
# Write docstrings clearly — they are the agent's instruction manual.

# ── Tool 1: Calculator ──────────────────────────────────────────
@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for any arithmetic: addition, subtraction,
    multiplication, division, powers, percentages.
    Examples: '2 + 2', '15 * 7', '100 / 4', '2 ** 10', '(5+3)*2'
    """
    try:
        # eval() computes the string expression.
        # Empty dicts block access to Python builtins for safety.
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result of '{expression}' = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


# ── Tool 2: Weather ─────────────────────────────────────────────
@tool
def get_weather(city: str) -> str:
    """
    Get the current weather for a given city.
    Use this whenever the user asks about weather, temperature,
    or conditions in any city.
    Supported cities: London, Paris, New York, Tokyo, Sydney,
    Mumbai, Berlin, Dubai, Chennai, Singapore.
    """
    # Simulated data — swap this dict for a real API call anytime
    weather_data = {
        "london":    {"temp": "15°C", "condition": "Cloudy",       "humidity": "78%"},
        "paris":     {"temp": "18°C", "condition": "Sunny",         "humidity": "65%"},
        "new york":  {"temp": "22°C", "condition": "Partly Cloudy", "humidity": "70%"},
        "tokyo":     {"temp": "25°C", "condition": "Clear",         "humidity": "60%"},
        "sydney":    {"temp": "20°C", "condition": "Windy",         "humidity": "72%"},
        "mumbai":    {"temp": "32°C", "condition": "Humid",         "humidity": "85%"},
        "berlin":    {"temp": "12°C", "condition": "Rainy",         "humidity": "80%"},
        "dubai":     {"temp": "38°C", "condition": "Sunny",         "humidity": "45%"},
        "chennai":   {"temp": "35°C", "condition": "Hot & Humid",   "humidity": "88%"},
        "singapore": {"temp": "30°C", "condition": "Thunderstorms", "humidity": "82%"},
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
            f"No weather data for '{city}'.\n"
            f"Try: London, Paris, New York, Tokyo, Sydney, "
            f"Mumbai, Berlin, Dubai, Chennai, Singapore."
        )


# ── Tool 3: Age Calculator ──────────────────────────────────────
@tool
def calculate_age(birth_year: int) -> str:
    """
    Calculate a person's current age from their birth year.
    Use this when the user asks how old someone is, or wants
    to know the age based on a year of birth.
    Example: birth_year = 1995
    """
    current_year = date.today().year

    if birth_year > current_year:
        return f"Birth year {birth_year} is in the future. Please enter a valid year."
    if birth_year < 1900:
        return f"Birth year {birth_year} is too far back. Please enter a year after 1900."

    age = current_year - birth_year
    return f"Someone born in {birth_year} is {age} years old in {current_year}."


# ================================================================
# SECTION 4 — Ollama model + Full Agent
# ================================================================

model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)

# The system prompt has two dynamic sections:
#   {memory_context} — filled with stored user facts before every turn
# This makes the agent personalised AND tool-capable at the same time.
SYSTEM_PROMPT = """You are a helpful, friendly assistant with memory and tools.

What you remember about the user:
--- MEMORY ---
{memory_context}
--------------

You have access to three tools:
  1. calculator    — evaluate any math expression
  2. get_weather   — get weather for a city
  3. calculate_age — calculate age from a birth year

Rules:
- Always use the correct tool for math, weather, or age questions.
- Personalise responses using memory — use the user's name if known.
- When the user shares personal facts, acknowledge them warmly.
- Be concise, warm, and helpful."""


def make_agent(memory_context: str) -> Agent:
    """Create (or recreate) the agent with up-to-date memory context."""
    return Agent(
        model=model,
        tools=[calculator, get_weather, calculate_age],
        system_prompt=SYSTEM_PROMPT.format(memory_context=memory_context),
    )


# Create the agent at startup with whatever memories already exist
agent = make_agent(format_memory_block(get_all_memories()))


# ================================================================
# SECTION 5 — One full chat turn
# ================================================================

def chat(user_input: str) -> str:
    """
    Full agent turn with memory:
    1. Extract personal facts from the message → save them
    2. Reload all memories → inject into system prompt
    3. Call agent → it picks the right tool or just replies
    4. Return the response text
    """
    global agent

    # Step 1: detect and store any new personal facts
    new_facts = extract_facts(user_input)
    for fact in new_facts:
        add_memory(fact)
        print(f"  💾 Remembered: {fact}")   # show the user what was saved

    # Step 2: refresh agent system prompt with all stored memories
    agent.system_prompt = SYSTEM_PROMPT.format(
        memory_context=format_memory_block(get_all_memories())
    )

    # Step 3: send message — agent decides whether to call a tool or reply directly
    response = agent(user_input)
    return str(response)


# ================================================================
# SECTION 6 — Interactive chat loop
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Challenge 4 — Full Agent (Strands + Ollama)")
    print("  Tools: Calculator | Weather | Age Calculator")
    print("  Memory: Persistent JSON (survives restarts)")
    print("=" * 60)
    print("\nTry asking:")
    print("  • My name is Nithya and I love Python")
    print("  • What is 256 * 48?")
    print("  • What's the weather in Chennai?")
    print("  • How old is someone born in 1998?")
    print("  • What is my name?")
    print("\nSpecial commands:")
    print("  memories → show all stored memories")
    print("  clear    → delete all memories")
    print("  exit     → quit")
    print("-" * 60 + "\n")

    while True:
        user_input = input("You: ").strip()

        # Exit cleanly
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye! Your memories are saved.")
            break

        # Skip blank lines
        if not user_input:
            continue

        # Show all stored memories
        if user_input.lower() == "memories":
            facts = get_all_memories()
            if facts:
                print("\n📋 Stored Memories:")
                for i, f in enumerate(facts, 1):
                    print(f"  {i}. {f}")
                print()
            else:
                print("\n  No memories stored yet.\n")
            continue

        # Wipe all memories
        if user_input.lower() == "clear":
            clear_all_memories()
            print("\n  ✅ All memories cleared.\n")
            continue

        # Normal turn
        response = chat(user_input)
        print(f"\nAgent: {response}\n")
        print("-" * 60)
