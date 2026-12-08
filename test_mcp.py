import asyncio
from mcp_client import get_all_tools, tavily_mcp_search

async def main():
    # query = "Latest news in AI"
    # await tavily_mcp_search(query)
    
    await get_all_tools()

if __name__ == "__main__":
    asyncio.run(main())