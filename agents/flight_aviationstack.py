import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from mcp_tools.mcp_client import aviation_mcp_all
from prompts import FLIGHT_AGENT_PROMPT
from state import TravelState
from utils.llm import llm


def flight_agent_aviationstack(state: TravelState):
    print("\n INSIDE FLIGHT AGENT \n")

    query = state["user_query"]

    try:

        airports = asyncio.run(aviation_mcp_all("list_airports"))

        airlines = asyncio.run(aviation_mcp_all("list_airlines"))

        print("\n Airports:", airports)
        print("\n Airlines:", airlines)

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query, airport_data=airports[:1000], airline_data=airlines[:1000]
        )

        flight_data = llm.invoke(
            [
                SystemMessage(content="You are an expert travel flight planner."),
                HumanMessage(content=prompt),
            ]
        ).content
    except Exception as e:
        print("\n Error in flight_agent:", e)
        flight_data = f"Flight information could not be retrieved due to an error: {e}"
    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Flight recommendations have been updated.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
