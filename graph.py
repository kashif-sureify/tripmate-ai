from langgraph.graph import END, START, StateGraph

from agents import (
    budget_agent,
    final_agent,
    flight_agent,
    guardrail_blocked_agent,
    hotel_agent,
    human_approval_agent,
    itinerary_agent,
    supervisor_agent,
    weather_agent,
)
from constants import AGENT_ORDER
from state import TravelState
from utils.db_config import get_checkpointer


ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return ROUTE_MAP["guardrail_blocked"]

    selected_agents = _selected_agents(state)
    if selected_agents:
        return ROUTE_MAP[selected_agents[0]]

    return ROUTE_MAP["itinerary_agent"]


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected_agents = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected_agents:
                return ROUTE_MAP[next_agent]
        return ROUTE_MAP["itinerary_agent"]

    return route


travelGraph = StateGraph(TravelState)

travelGraph.add_node("supervisor", supervisor_agent)
travelGraph.add_node("guardrail_blocked", guardrail_blocked_agent)
travelGraph.add_node("flight_agent", flight_agent)
travelGraph.add_node("hotel_agent", hotel_agent)
travelGraph.add_node("weather_agent", weather_agent)
travelGraph.add_node("budget_agent", budget_agent)
travelGraph.add_node("itinerary_agent", itinerary_agent)
travelGraph.add_node("human_approval", human_approval_agent)
travelGraph.add_node("final_agent", final_agent)

travelGraph.add_edge(START, "supervisor")
travelGraph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)
travelGraph.add_conditional_edges(
    "flight_agent", route_after_agent("flight_agent"), ROUTE_MAP
)
travelGraph.add_conditional_edges(
    "hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP
)
travelGraph.add_conditional_edges(
    "weather_agent", route_after_agent("weather_agent"), ROUTE_MAP
)
travelGraph.add_conditional_edges(
    "budget_agent", route_after_agent("budget_agent"), ROUTE_MAP
)

travelGraph.add_edge("itinerary_agent", "human_approval")
travelGraph.add_edge("human_approval", "final_agent")
travelGraph.add_edge("final_agent", END)
travelGraph.add_edge("guardrail_blocked", END)

checkpointer = get_checkpointer()

app_graph = travelGraph.compile(checkpointer=checkpointer)
