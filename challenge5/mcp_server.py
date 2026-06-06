# ================================================================
# Challenge 5 — Local MCP Server
# ================================================================
#
# What is MCP?
#   Model Context Protocol (MCP) is an open standard that lets AI
#   agents call external tools over a standard interface — like a
#   USB standard but for AI tools.
#
# What this file does:
#   Runs a local MCP server that exposes 4 tools:
#     1. add_numbers       — adds two numbers
#     2. get_weather       — returns weather for a city
#     3. get_joke          — returns a random programming joke
#     4. calculate_age     — returns age from birth year
#
# How it works:
#   - starter.py launches THIS file as a subprocess
#   - They communicate over stdin/stdout using the MCP protocol
#   - starter.py never needs to know HOW the tools work internally
#
# Run standalone (for testing):
#   python3 mcp_server.py
# ================================================================

from datetime import date
from mcp.server.fastmcp import FastMCP   # FastMCP = easy way to build MCP servers

# Create the MCP server and give it a name
# This name appears when the agent lists available tools
mcp = FastMCP("LocalToolServer")


# ================================================================
# MCP TOOL 1 — Add Numbers
# ================================================================
# @mcp.tool() registers this function as an MCP tool.
# The docstring is what the AI reads to decide when to call it.

@mcp.tool()
def add_numbers(a: float, b: float) -> str:
    """
    Add two numbers together and return the result.
    Use this for any addition operation.
    Example: add_numbers(3.5, 2.1) returns 'Result: 3.5 + 2.1 = 5.6'
    """
    result = a + b
    return f"Result: {a} + {b} = {result}"


# ================================================================
# MCP TOOL 2 — Get Weather
# ================================================================

@mcp.tool()
def get_weather(city: str) -> str:
    """
    Get the current weather for a city.
    Use this when the user asks about weather or temperature.
    Available cities: London, Tokyo, New York, Paris, Chennai,
    Mumbai, Sydney, Berlin, Dubai, Singapore.
    """
    weather_data = {
        "london":    {"temp": "15°C", "condition": "Cloudy",       "humidity": "78%"},
        "tokyo":     {"temp": "25°C", "condition": "Clear",         "humidity": "60%"},
        "new york":  {"temp": "22°C", "condition": "Partly Cloudy", "humidity": "70%"},
        "paris":     {"temp": "18°C", "condition": "Sunny",         "humidity": "65%"},
        "chennai":   {"temp": "35°C", "condition": "Hot & Humid",   "humidity": "88%"},
        "mumbai":    {"temp": "32°C", "condition": "Humid",         "humidity": "85%"},
        "sydney":    {"temp": "20°C", "condition": "Windy",         "humidity": "72%"},
        "berlin":    {"temp": "12°C", "condition": "Rainy",         "humidity": "80%"},
        "dubai":     {"temp": "38°C", "condition": "Sunny",         "humidity": "45%"},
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
    return (
        f"No weather data for '{city}'. "
        f"Try: London, Tokyo, New York, Paris, Chennai, "
        f"Mumbai, Sydney, Berlin, Dubai, Singapore."
    )


# ================================================================
# MCP TOOL 3 — Get a Programming Joke
# ================================================================

@mcp.tool()
def get_joke() -> str:
    """
    Return a random programming joke to lighten the mood.
    Use this when the user asks for a joke or wants to have fun.
    """
    import random
    jokes = [
        "Why do programmers prefer dark mode? Because light attracts bugs!",
        "How many programmers does it take to change a light bulb? None — that's a hardware problem.",
        "A SQL query walks into a bar, walks up to two tables and asks: 'Can I join you?'",
        "Why do Java developers wear glasses? Because they don't C#!",
        "What's a computer's favourite snack? Microchips.",
        "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads.",
        "Why did the programmer quit? Because they didn't get arrays (a raise).",
        "To understand recursion, you must first understand recursion.",
        "There are 10 types of people: those who understand binary and those who don't.",
        "A byte walks into a bar looking pale. The bartender asks: 'What's wrong?' 'Bit flip.'",
    ]
    return random.choice(jokes)


# ================================================================
# MCP TOOL 4 — Calculate Age
# ================================================================

@mcp.tool()
def calculate_age(birth_year: int) -> str:
    """
    Calculate a person's age from their birth year.
    Use this when the user asks how old someone is.
    Example: calculate_age(1995) returns their current age.
    """
    current_year = date.today().year

    if birth_year > current_year:
        return f"Birth year {birth_year} is in the future."
    if birth_year < 1900:
        return f"Birth year {birth_year} is too far back. Use a year after 1900."

    age = current_year - birth_year
    return f"Someone born in {birth_year} is {age} years old in {current_year}."


# ================================================================
# Entry point — run the MCP server
# ================================================================
# When starter.py launches this as a subprocess, FastMCP listens
# on stdin/stdout and handles all MCP protocol communication.

if __name__ == "__main__":
    # transport="stdio" means communicate via stdin/stdout —
    # this is the standard way for local MCP servers
    mcp.run(transport="stdio")
