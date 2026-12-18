import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from prompts import BUDGET_SYSTEM_PROMPT
from state import TravelState
from utils.llm import llm


def budget_agent(state: TravelState):

    user_query = state["user_query"]
    trip_constraints = state.get("trip_constraints", {})
    flight_results = state.get("flight_results", "")
    hotel_results = state.get("hotel_results", "")
    weather_results = state.get("weather_results", "")

    budget_prompt = BUDGET_SYSTEM_PROMPT.format(
        user_query=user_query,
        trip_constraints=json.dumps(trip_constraints),
        flight_results=flight_results,
        hotel_results=hotel_results,
        weather_results=json.dumps(weather_results),
    )

    budget_response = llm.invoke(
        [
            SystemMessage(content="You are a budget analysis agent."),
            HumanMessage(content=budget_prompt),
        ],
        max_tokens=2000,
    )

    return {
        "budget_results": budget_response.content,
        "messages": [
            AIMessage(content=f"Budget analysis completed for query: {user_query}")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
