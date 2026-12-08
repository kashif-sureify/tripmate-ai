import os
import asyncio
import certifi
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
AVIATIONSTACK_API_KEY = os.environ.get("AVIATIONSTACK_API_KEY")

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

