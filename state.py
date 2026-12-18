import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage


class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    trip_data: dict  # start_date, num_travelers, num_days, source, destination (set by supervisor_agent)

    # Trip details extracted from the user's query
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # Supervisor + guarddrails state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # New budget + HITL state
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: int


def empty_constraints() -> dict[str, Any]:
    return {
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


def initial_state(user_query: str) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "trip_data": {},  # filled in by the supervisor
        "guardrail_allowed": True,
        "guardrail_reason": "",
        "selected_agents": [],
        "trip_constraints": empty_constraints(),
        "supervisor_reasoning": "",
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "budget_results": "",
        "itinerary": "",
        "approval_request": "",
        "approved": False,
        "human_feedback": "",
        "final_response": "",
        "llm_calls": 0,
    }
