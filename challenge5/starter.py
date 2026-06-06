# ================================================================
# Challenge 5 — MCP Chatbot
# Strands SDK + Ollama llama3.2:3b + Local MCP Server
#
# Architecture:
#
#   ┌─────────────┐   MCP Protocol   ┌──────────────────┐
#   │  starter.py │ ◄──────────────► │  mcp_server.py   │
#   │  (Agent)    │   stdin/stdout   │  (Tool Server)   │
#   └─────────────┘                  └──────────────────┘
#         │
#         │ Ollama API
#         ▼
#   ┌─────────────┐
#   │ llama3.2:3b │
#   └─────────────┘
#
# What is MCP?
#   Model Context Protocol — an open standard (like USB for AI tools).
#   Tools live in a separate server process. The agent connects to
#   that server and uses its tools without knowing how they work.
#
# Run:
#   python3 starter.py
#   (mcp_server.py launches automatically as a subprocess)
# ================================================================

import os
import sys

# Strands core imports
from strands import Agent
from strands.models.ollama import OllamaModel
from strands.tools.mcp import MCPClient          # connects to any MCP server

# MCP transport — stdio means communicate via stdin/stdout
from mcp.client.stdio import stdio_client, StdioServerParameters


# ================================================================
# SECTION 1 — Locate the MCP server script
# ================================================================
# mcp_server.py must sit in the same folder as starter.py.
# We build an absolute path so it works no matter which directory
# you launch python3 from.

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MCP_SERVER_PATH = os.path.join(BASE_DIR, "mcp_server.py")

if not os.path.exists(MCP_SERVER_PATH):
    print(f"ERROR: mcp_server.py not found at: {MCP_SERVER_PATH}")
    print("Make sure mcp_server.py is in the same folder as starter.py.")
    sys.exit(1)


# ================================================================
# SECTION 2 — Ollama model (same as all previous challenges)
# ================================================================

model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)


# ================================================================
# SECTION 3 — System prompt for the agent
# ================================================================

SYSTEM_PROMPT = """You are a helpful assistant connected to a local MCP tool server.

You have access to these MCP tools:
  • add_numbers    — add two numbers together
  • get_weather    — get current weather for a city
  • get_joke       — get a random programming joke
  • calculate_age  — calculate someone's age from their birth year

Always use the correct tool when the user's question matches one.
Be friendly, concise, and helpful."""


# ================================================================
# SECTION 4 — MCP transport factory
# ================================================================
# MCPClient needs a callable that returns an async context manager.
# stdio_client() does exactly this — it launches a subprocess and
# communicates over stdin/stdout using the MCP protocol.
#
# StdioServerParameters tells it WHAT to launch:
#   command = "python3"
#   args    = [path to mcp_server.py]

def make_transport():
    """
    Returns the MCP stdio transport connected to our local server.
    MCPClient calls this function to open the connection.
    """
    return stdio_client(
        StdioServerParameters(
            command="python3",
            args=[MCP_SERVER_PATH],
        )
    )


# ================================================================
# SECTION 5 — Run the chatbot
# ================================================================

def run_chatbot():
    """
    1. Create MCPClient with our transport factory
    2. Open the connection (starts mcp_server.py subprocess)
    3. Fetch available tools from the server
    4. Create Strands Agent with those MCP tools
    5. Run the interactive chat loop
    """

    print("=" * 60)
    print("  Challenge 5 — MCP Chatbot")
    print("  Strands SDK + Ollama llama3.2:3b + MCP")
    print("=" * 60)
    print(f"\nStarting MCP server: {MCP_SERVER_PATH}")
    print("Connecting...", end=" ", flush=True)

    # MCPClient wraps the transport factory.
    # The `with` block opens the connection and keeps it alive.
    # When the block exits, the subprocess is cleaned up automatically.
    mcp_client = MCPClient(make_transport)

    with mcp_client:
        print("connected!\n")

        # Fetch the list of tools the MCP server exposes.
        # Each tool has a name, description, and input schema.
        mcp_tools = mcp_client.list_tools_sync()

        print(f"✅ Loaded {len(mcp_tools)} MCP tools:")
        for t in mcp_tools:
            print(f"   • {t.tool_name}")
        print()

        # ── Create the agent with MCP tools ──────────────────────
        # Strands accepts mcp_tools just like regular @tool functions.
        # The agent reads each tool's docstring to know when to use it.
        agent = Agent(
            model=model,
            tools=mcp_tools,          # ← MCP tools passed directly
            system_prompt=SYSTEM_PROMPT,
        )

        # ── Interactive chat loop ─────────────────────────────────
        print("MCP Chatbot ready!")
        print("\nTry asking:")
        print("  • What is 47.5 + 82.3?")
        print("  • What's the weather in Chennai?")
        print("  • Tell me a programming joke")
        print("  • How old is someone born in 1997?")
        print("\nSpecial commands:")
        print("  tools → list all available MCP tools")
        print("  exit  → quit")
        print("-" * 60 + "\n")

        while True:
            user_input = input("You: ").strip()

            # Exit
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye!")
                break

            # Skip blank lines
            if not user_input:
                continue

            # List MCP tools on demand
            if user_input.lower() == "tools":
                print("\n🔧 Available MCP Tools:")
                for t in mcp_tools:
                    print(f"  • {t.tool_name}")
                print()
                continue

            # Send to agent — it decides which MCP tool to call,
            # calls it on the server, and returns the final reply.
            response = agent(user_input)
            print(f"\nAgent: {response}\n")
            print("-" * 60)


# ================================================================
# SECTION 6 — Entry point
# ================================================================

if __name__ == "__main__":
    run_chatbot()
