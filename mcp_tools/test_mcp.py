import asyncio
from mcp_client import get_all_tools, tavily_mcp_search, kiwi_mcp_all

from custom_weather_mcp_server import get_weather

async def main():
    # query = "Latest news in AI"
    # await tavily_mcp_search(query)
    
    # await kiwi_mcp_all("search-flight", {
    #     "flyFrom": "DEL",
    #     "flyTo": "GOI",
    #     "departureDate": "01/07/2024",
    #     "adults": 1,
    #     "currency": "INR",
    #     "sort": "price",
    # })
    
    await get_all_tools()
    # await get_weather("London")

if __name__ == "__main__":
    asyncio.run(main())