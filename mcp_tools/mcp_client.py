import os
import json
import asyncio
import sys
from pathlib import Path
import certifi
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

PROJECT_DIR = Path(__file__).resolve().parent
WEATHER_SERVER_PATH = PROJECT_DIR / "custom_weather_mcp_server.py"

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
AVIATIONSTACK_API_KEY = os.environ.get("AVIATIONSTACK_API_KEY")
WEATHER_API_KEY = os.environ.get("WEATHER_API_KEY")

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}",
        },
        "aviationstack": {
            "transport": "stdio",
            "command": "uvx",
            "args": ["aviationstack-mcp"],
            "env": {"AVIATION_STACK_API_KEY": AVIATIONSTACK_API_KEY},
        },
        "kiwi": {
            "transport": "streamable_http",
            "url": "https://mcp.kiwi.com",
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(WEATHER_SERVER_PATH)],
            "env": {"WEATHER_API_KEY": WEATHER_API_KEY},
        }
    }
)


async def get_all_tools():
    tools = await client.get_tools()
    print("\n Available tools:")
    for tool in tools:
        print(f"- {tool.name}")
    return tools


tavily_search_tool = None


async def get_tavily_search_tool():
    global tavily_search_tool
    if tavily_search_tool is None:
        tools = await get_all_tools()
        for tool in tools:
            print(f"- {tool.name}")

        tavily_search_tool = next(
            (tool for tool in tools if tool.name == "tavily_search"), None
        )
    return tavily_search_tool



###############################################################################
# Tavily and Aviation Tool
###############################################################################

search_tool = None
aviation_tools = {}


async def initialize_mcp():

    global search_tool
    global aviation_tools

    if search_tool is not None and aviation_tools:
        return

    tools = await client.get_tools()

    print("\n Available MCP tools: \n")

    for tool in tools:
        print(f"- {tool.name}")

    search_tool = next(
        (
            tool
            for tool in tools
            if tool.name == "tavily_search"
        ), None)
    
    aviation_tools = {
        tool.name: tool
        for tool in tools
        if tool.name != "tavily_search"
    }

async def tavily_mcp_search(query: str):
    await initialize_mcp()
    
    result = await search_tool.ainvoke(
        {
            "query": query
        }
    )
    return result

async def aviation_mcp_all(tool_name: str, tool_args: dict = None):
    
    tools = await client.get_tools()
    tool = next(
        (t for t in tools if t.name == tool_name),
        None
    )
    if tool is None:
        print(f"Tool '{tool_name}' not found.")
        return None
    result = await tool.ainvoke(tool_args or {})
    return result

########################################################
## Kiwi MCP
########################################################

async def kiwi_mcp_all(tool_name: str, tool_args: dict = None):
    tools = await client.get_tools()
    tool = next(
        (t for t in tools if t.name == tool_name),
        None
    )
    if tool is None:
        print(f"Tool '{tool_name}' not found.")
        return None
    result = await tool.ainvoke(tool_args or {})
    return result

########################################################
## Weather MCP 
########################################################

weather_tool = None
forecast_tool = None

async def initialize_weather_tools():
    global weather_tool
    global forecast_tool

    if (
        weather_tool is not None and forecast_tool is not None
    ):
        return
    
    if not WEATHER_SERVER_PATH.exists():
        raise FileNotFoundError(
            f"Weather server not found at {WEATHER_SERVER_PATH}"
        )
    
    tools = await client.get_tools(
        server_name="weather"
    )
    
    tools_by_name = {
        tool.name: tool
        for tool in tools
    }
    
    missing_tools = []
    
    if "get-weather" not in tools_by_name:
        missing_tools.append("get-weather")
    if "get-forecast" not in tools_by_name:
        missing_tools.append("get-forecast")

    if missing_tools:
        available_tools = ", ".join(tools_by_name.keys())
        
        raise RuntimeError(
            f"Missing tools: {', '.join(missing_tools)}. Available tools: {available_tools}"
        )

    weather_tool = tools_by_name.get("get-weather")

    forecast_tool = tools_by_name.get("get-forecast")
    
def parse_mcp_json(result):
    """MCP tools return [{"type": "text", "text": "<json string>"}]; return the parsed dict.

    Falls back to the plain text if the block is not valid JSON.
    """
    if isinstance(result, list) and result and isinstance(result[0], dict):
        text = result[0].get("text", "")
    else:
        text = result
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text

async def weather_mcp_current(city: str):
    await initialize_weather_tools()
    if weather_tool is None:
        raise RuntimeError("Weather tool is not initialized.")
    result = await weather_tool.ainvoke({"city": city})
    return parse_mcp_json(result)

async def weather_mcp_forecast(city: str):
    await initialize_weather_tools()
    if forecast_tool is None:
        raise RuntimeError("Forecast tool is not initialized.")
    result = await forecast_tool.ainvoke({"city": city})
    return parse_mcp_json(result)
