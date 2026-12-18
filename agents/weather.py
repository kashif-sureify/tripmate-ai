import asyncio

from langchain_core.messages import AIMessage

from mcp_tools.mcp_client import weather_mcp_current, weather_mcp_forecast
from state import TravelState


def weather_agent(state: TravelState):
    city = state["trip_data"]["destination"]
    weather_data = asyncio.run(weather_mcp_current(city))

    forcast_data = asyncio.run(weather_mcp_forecast(city))
    return {
        "weather_results": {"current": weather_data, "forecast": forcast_data},
        "messages": [AIMessage(content=f"Found weather results for city: {city}")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
