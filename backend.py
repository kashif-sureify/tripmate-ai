import asyncio
import os
import certifi
from dotenv import load_dotenv, find_dotenv
from typing import Any, TypedDict, Annotated
from datetime import date, timedelta
import json
import operator
import uuid
import httpx
import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, AnyMessage
from langgraph.types import Command, interrupt

from langchain_groq import ChatGroq
from tools.flight_tool import search_flights, resolve_location_to_iata
from tools.tavily_tool import tavily_search
from mcp_tools.mcp_client import (
    tavily_mcp_search,
    aviation_mcp_all,
    kiwi_mcp_all,
    weather_mcp_current,
    weather_mcp_forecast,
    parse_mcp_json,
)
from mcp_tools.prompt_extraction import build_trip_data
from prompts import (
    ITINERARY_SYSTEM_PROMPT,
    ITINERARY_USER_TEMPLATE,
    FINAL_SYSTEM_PROMPT,
    FINAL_USER_TEMPLATE,
    HOTEL_SEARCH_QUERY_TEMPLATE,
    FLIGHT_AGENT_PROMPT,
    SUPERVISOR_SYSTEM_PROMPT,
    GUARDRAIL_SYSTEM_PROMPT,
    BUDGET_SYSTEM_PROMPT,
)

load_dotenv(find_dotenv())


def get_database_url():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is not set")

    if "sslmode" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url += f"{separator}sslmode=require"
    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is not set")

# Force IPv4 and set timeouts: on some networks IPv6 to api.groq.com is blackholed, and
# Python tries IPv6 first with no connect timeout, so the call hangs forever.
_http_client = httpx.Client(
    transport=httpx.HTTPTransport(local_address="0.0.0.0"),
    timeout=httpx.Timeout(60.0, connect=10.0),
)

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.4,
    reasoning_effort="low",  # gpt-oss thinks before answering; "low" saves tokens and time
    http_client=_http_client,
    max_retries=2,
)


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


KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "itinerary_agent",
    "budget_agent",
}

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """
    Extract the first complete JSON object from the model.
    """
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("No valid JSON object found in the text")
    return json.loads(text[start : end + 1])


def _empty_constraints() -> dict[str, Any]:
    return {
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# ====================================
# Supervisor Agent + Input guardrails
# ====================================


def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    guardrail_prompt = GUARDRAIL_SYSTEM_PROMPT.format(query=query)

    try:
        guardrail_raw = _llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = _json_from_llm(guardrail_raw)
        allowed = guardrail_result.get("allowed", True)
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()

        llm_calls += 1
    except Exception as e:
        print(f"Guardrail fallback used: {e}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": guardrail_reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(
                    content=f"Guardrail allowed: {allowed}. Reason: {guardrail_reason}"
                )
            ],
            "llm_calls": llm_calls,
        }
    supervisor_prompt = SUPERVISOR_SYSTEM_PROMPT.format(
        query=query, today=date.today().isoformat()
    )

    try:
        supervisor_raw = _llm_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = _json_from_llm(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            agent
            for agent in AGENT_ORDER
            if agent in requested_agents and agent in AGENT_ORDER
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")
        constraints = _empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            for key in constraints:  # keep only the known fields
                if parsed_constraints.get(key):
                    constraints[key] = parsed_constraints[key]

        # Trip facts come from the same LLM call (no separate extraction call).
        trip_data = build_trip_data(parsed.get("trip_data"))

        reasoning = str(parsed.get("reasoning", "")).strip()

        llm_calls += 1
    except Exception as e:
        print(f"Supervisor agent failed: {e}")
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        trip_data = build_trip_data({})
        reasoning = "Supervisor agent failed, defaulting to all agents in order."
    return {
        "guardrail_allowed": allowed,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "trip_data": trip_data,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content=f"Supervisor reasoning: {reasoning}")],
        "llm_calls": llm_calls,
    }


# ============================
# Guardrail blocked response
# ============================


def guardrail_blocked_agent(state: TravelState):
    reason = (
        state.get("final_response")
        or state.get("guardrail_reason")
        or ("This request was blocked by the travel input guardrail.")
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=f"Guardrail blocked: {reason}")],
    }


# def flight_agent(state: TravelState):
#     query = state["user_query"]
#     flight_results = search_flights(query)

#     return {
#         "flight_results": flight_results,
#         "messages": [
#             AIMessage(content=f"Found flight results for query: {query}")
#         ],
#         "llm_calls": state.get("llm_calls", 0) + 1
#     }


def flight_agent(state: TravelState):
    print("\n INSIDE FLIGHT AGENT \n")

    trip = state["trip_data"]

    # Kiwi reads "Goa" as Genoa, so turn the city names into IATA codes (GOI).
    fly_from = resolve_location_to_iata(trip["source"])
    fly_to = resolve_location_to_iata(trip["destination"])
    departure_date = date.fromisoformat(trip["start_date"])
    # Day 1 is the arrival day and the last day is the departure day, so fly back on day N.
    return_date = departure_date + timedelta(days=max(trip["num_days"] - 1, 1))

    try:
        result = asyncio.run(
            kiwi_mcp_all(
                "search-flight",
                {
                    "flyFrom": fly_from,
                    "flyTo": fly_to,
                    "departureDate": departure_date.strftime("%d/%m/%Y"),
                    "returnDate": return_date.strftime("%d/%m/%Y"),
                    "adults": trip["num_travelers"],
                    "currency": "INR",
                    "sort": "price",
                },
            )
        )

        # Kiwi returns ~50k chars of JSON for a round trip; keep the 3 cheapest as one short line each
        # (plain text uses far fewer tokens than JSON).
        data = json.loads(result[0]["text"])
        flights = []
        for f in data.get("itineraries", [])[:3]:
            legs = []
            for label, direction in (("out", "outbound"), ("back", "inbound")):
                leg = f.get(direction)
                if leg:
                    airlines = ", ".join(
                        {s.get("carrierName") for s in leg.get("segments", [])}
                    )
                    legs.append(
                        f"{label} {'>'.join(leg.get('route', []))} "
                        f"{leg['departureTime'][:16].replace('T', ' ')} > {leg['arrivalTime'][:16].replace('T', ' ')}, "
                        f"{leg.get('stops')} stops, {airlines}"
                    )
            flights.append(
                f"{len(flights) + 1}. {f.get('priceFormatted')} | "
                + " | ".join(legs)
                + f" | {f.get('bookingUrl')}"
            )
        flight_data = (
            f"Kiwi.com round trip {fly_from}<->{fly_to}, depart {departure_date}, return {return_date}, "
            f"{trip['num_travelers']} traveler(s). Price = total for the whole round trip and all travelers.\n"
            + ("\n".join(flights) or "No flights found for these dates.")
        )
    except Exception as e:
        print("\n Error in flight_agent:", e)
        flight_data = f"Flight search failed due to an error: {e}"

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content=f"Searched Kiwi.com round-trip flights {fly_from} <-> {fly_to}."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# AviationStack version (list_airports / list_airlines are not on the free plan).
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


def hotel_agent(state: TravelState):
    query = HOTEL_SEARCH_QUERY_TEMPLATE.format(**state["trip_data"])
    hotel_results = asyncio.run(tavily_mcp_search(query))

    # Tavily returns full JSON (scores, ids, long snippets); keep title, url and a short snippet.
    data = parse_mcp_json(hotel_results)
    results = data.get("results", []) if isinstance(data, dict) else []
    hotel_results = (
        "\n".join(
            f"{i}. {r.get('title', '').strip()} | {r.get('url')} | {' '.join((r.get('content') or '').split())[:250]}"
            for i, r in enumerate(results[:5], 1)
        )
        or str(hotel_results)[:1500]
    )

    return {
        "hotel_results": hotel_results,
        "messages": [AIMessage(content=f"Found hotel results for query: {query}")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def weather_agent(state: TravelState):
    city = state["trip_data"]["destination"]
    weather_data = asyncio.run(weather_mcp_current(city))

    forcast_data = asyncio.run(weather_mcp_forecast(city))
    return {
        "weather_results": {"current": weather_data, "forecast": forcast_data},
        "messages": [AIMessage(content=f"Found weather results for city: {city}")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Budget Agent
# =========================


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


# =========================


def itinerary_agent(state: TravelState):
    # Keep only the first N characters (~4 chars = 1 token) to stay under Groq's 8,000 TPM limit.
    prompt = ITINERARY_USER_TEMPLATE.format(
        user_query=state["user_query"],
        trip_details=json.dumps(state["trip_data"]),
        flight_results=str(state["flight_results"])[:1500],
        hotel_results=str(state["hotel_results"])[:1800],
        weather_results=json.dumps(state["weather_results"])[:1000],
        trip_constraints=json.dumps(state.get("trip_constraints", {})),
    )
    # max_tokens caps the reply length; Groq counts it toward the 8,000 TPM limit.
    response = llm.invoke(
        [
            SystemMessage(content="You are an itinerary planning agent."),
            HumanMessage(content=prompt),
        ],
        max_tokens=2000,
    )

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itinerary": response.content,
        "approval_request": approval_request,
        "messages": [
            AIMessage(content="Draft itinerary generated for human approval ")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Human-in-the-Loop approval
# =========================


def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.

    review = interrupt(
        {
            "question": "Do you approve the generated itinerary?",
            "draft_itinerary": state.get("itinerary"),
            "approval_request": state.get("approval_request"),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional feedback from the human reviewer",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = review.get("feedback", "").strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval received.")],
    }


def final_agent(state: TravelState):

    if state.get("approved", False):
        review_instruction = (
            "The user approved the draft. Preserve its decisions while polishing it."
        )
    else:
        review_instruction = f"""
        The user requested a revision. Apply this feedback carefully:
        {state.get('human_feedback', '') or 'Improve the draft before finalizing it.'}
        """

    # Keep only the first N characters (~4 chars = 1 token) to stay under Groq's 8,000 TPM limit.
    final_prompt = FINAL_USER_TEMPLATE.format(
        user_query=state["user_query"],
        trip_details=json.dumps(state["trip_data"]),
        flight_results=str(state["flight_results"])[:1500],
        hotel_results=str(state["hotel_results"])[:1800],
        weather_results=json.dumps(state["weather_results"])[:1000],
        itinerary=str(state["itinerary"])[:4500],
        review_instruction=review_instruction,
        trip_constraints=state.get("trip_constraints", {}),
    )
    final_response = llm.invoke(
        [
            SystemMessage(content=FINAL_SYSTEM_PROMPT),
            HumanMessage(content=final_prompt),
        ],
        max_tokens=3000,
    )

    return {
        "final_response": final_response.content,
        "messages": [final_response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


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

DATABASE_URL = get_database_url()

_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)


checkpointer = PostgresSaver(_conn)
checkpointer.setup()

app_graph = travelGraph.compile(checkpointer=checkpointer)

# =========================
# FastAPI-facing helpers
# =========================

def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {
        "value": payload
    }
    
def _serialize_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)
    
    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get("itinerary", "")
        
    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results"),
        "hotel_results": result.get("hotel_results"),
        "weather_results": result.get("weather_results"),
        "budget_results": result.get("budget_results"),
        "itinerary": (
            interrupt_payload.get("draft_itinerary")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved", False),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


def _initial_state(user_query: str) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "trip_data": {},  # filled in by the supervisor
        "guardrail_allowed": True,
        "guardrail_reason": "",
        "selected_agents": [],
        "trip_constraints": _empty_constraints(),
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


def run_trip(user_query: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = str(uuid.uuid4().hex)

    config = {"configurable": {"thread_id": thread_id}}

    result = app_graph.invoke(_initial_state(user_query), config)

    return _serialize_result(result, thread_id)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
    ):
    """Resume the travel agent workflow with approval and feedback."""
    
    if not thread_id:
        raise ValueError("thread_id is required to resume the travel agent workflow.")
    
    config = {"configurable": {"thread_id": thread_id}}
    
    result = app_graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback.strip()}),
        config,
    )
    return _serialize_result(result, thread_id)


def revise_trip(thread_id: str, feedback: str):
    """Change a finished plan (e.g. "make the hotels cheaper") without searching again."""
    if not thread_id or not feedback.strip():
        raise ValueError("thread_id and feedback are required to revise a plan.")

    config = {"configurable": {"thread_id": thread_id}}
    values = app_graph.get_state(config).values
    plan = values.get("final_response")
    if not plan or not values.get("guardrail_allowed", True):
        raise ValueError("There is no finished plan on this thread to revise.")

    prompt = (
        f"<current_plan>\n{str(plan)[:4500]}\n</current_plan>\n\n"
        f"<trip_details>\n{json.dumps(values.get('trip_data', {}))}\n</trip_details>\n\n"
        f"<change_request>\n{feedback.strip()}\n</change_request>\n\n"
        "Apply the change request to the current plan. Keep the same six sections and format. "
        "Change only what the request needs. Do not invent new flights, hotels or prices."
    )
    response = llm.invoke(
        [SystemMessage(content=FINAL_SYSTEM_PROMPT), HumanMessage(content=prompt)],
        max_tokens=3000,
    )

    app_graph.update_state(
        config,
        {
            "final_response": response.content,
            "messages": [HumanMessage(content=feedback.strip()), response],
            "llm_calls": values.get("llm_calls", 0) + 1,
        },
        as_node="final_agent",
    )
    return _serialize_result(app_graph.get_state(config).values, thread_id)


def stream_trip(user_query: str, thread_id: str | None = None):
    """Yield (node_name, state_update) as each graph node finishes."""
    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}

    for chunk in app_graph.stream(
        _initial_state(user_query), config, stream_mode="updates"
    ):
        for node_name, update in chunk.items():
            yield node_name, update


# =========================
# Live progress for the UI
# =========================


def _stream_events(graph_input, thread_id: str):
    """Run the graph and yield one small dict per step, for the UI to show progress:

        thread   -> the thread id
        running  -> an agent started        (agent)
        done     -> an agent finished       (agent)
        waiting  -> paused for human review (agent)
        plan     -> the supervisor's choice (selected_agents, supervisor_reasoning, guardrail_allowed)
        result   -> the final answer, same dict as run_trip() returns
    """
    config = {"configurable": {"thread_id": thread_id}}
    yield {"event": "thread", "thread_id": thread_id}

    interrupt_info = None
    # "tasks" tells us when a node starts and ends; "updates" gives us what it returned.
    for mode, data in app_graph.stream(
        graph_input, config, stream_mode=["tasks", "updates"]
    ):
        if mode == "tasks":
            if "input" in data:  # only a start event has "input"
                event = "running"
            elif data.get("interrupts"):
                event = "waiting"
            else:
                event = "done"
            yield {"event": event, "agent": data["name"]}

        elif "supervisor" in data:
            update = data["supervisor"]
            yield {
                "event": "plan",
                "selected_agents": update["selected_agents"],
                "supervisor_reasoning": update["supervisor_reasoning"],
                "guardrail_allowed": update["guardrail_allowed"],
            }

        elif "__interrupt__" in data:
            interrupt_info = data["__interrupt__"]

    result = dict(app_graph.get_state(config).values)
    if interrupt_info:
        result["__interrupt__"] = interrupt_info
    yield {"event": "result", **_serialize_result(result, thread_id)}


def stream_trip_events(user_query: str, thread_id: str | None = None):
    return _stream_events(_initial_state(user_query), thread_id or uuid.uuid4().hex)


def stream_resume_events(thread_id: str, approved: bool, feedback: str = ""):
    resume = Command(resume={"approved": approved, "feedback": feedback.strip()})
    return _stream_events(resume, thread_id)
