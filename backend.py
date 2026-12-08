import asyncio
import os
import certifi
from dotenv import load_dotenv, find_dotenv
from typing import TypedDict, Annotated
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

from langchain_groq import ChatGroq
from tools.flight_tool import search_flights, resolve_location_to_iata
from tools.tavily_tool import tavily_search
from mcp_tools.mcp_client import tavily_mcp_search, aviation_mcp_all, kiwi_mcp_all, weather_mcp_current, weather_mcp_forecast, parse_mcp_json
from mcp_tools.prompt_extraction import extract_prompt_data
from prompts import (
    ITINERARY_SYSTEM_PROMPT,
    ITINERARY_USER_TEMPLATE,
    FINAL_SYSTEM_PROMPT,
    FINAL_USER_TEMPLATE,
    HOTEL_SEARCH_QUERY_TEMPLATE,
    FLIGHT_AGENT_PROMPT,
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
    trip_data: dict  # start_date, num_travelers, num_days, source, destination (from extract_prompt_data)
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str
    llm_calls: int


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
        result = asyncio.run(kiwi_mcp_all("search-flight", {
            "flyFrom": fly_from,
            "flyTo": fly_to,
            "departureDate": departure_date.strftime("%d/%m/%Y"),
            "returnDate": return_date.strftime("%d/%m/%Y"),
            "adults": trip["num_travelers"],
            "currency": "INR",
            "sort": "price",
        }))

        # Kiwi returns ~50k chars of JSON for a round trip; keep the 3 cheapest as one short line each
        # (plain text uses far fewer tokens than JSON).
        data = json.loads(result[0]["text"])
        flights = []
        for f in data.get("itineraries", [])[:3]:
            legs = []
            for label, direction in (("out", "outbound"), ("back", "inbound")):
                leg = f.get(direction)
                if leg:
                    airlines = ", ".join({s.get("carrierName") for s in leg.get("segments", [])})
                    legs.append(
                        f"{label} {'>'.join(leg.get('route', []))} "
                        f"{leg['departureTime'][:16].replace('T', ' ')} > {leg['arrivalTime'][:16].replace('T', ' ')}, "
                        f"{leg.get('stops')} stops, {airlines}"
                    )
            flights.append(f"{len(flights) + 1}. {f.get('priceFormatted')} | " + " | ".join(legs) + f" | {f.get('bookingUrl')}")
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
        "messages": [AIMessage(content=f"Searched Kiwi.com round-trip flights {fly_from} <-> {fly_to}.")],
        "llm_calls": state.get("llm_calls", 0),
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
            query=query,
            airport_data=airports[:1000], airline_data=airlines[:1000]
        )

        flight_data = llm.invoke(
            [
                SystemMessage(
                    content="You are an expert travel flight planner."
                ),
                HumanMessage(content=prompt),
            ]
        ).content
    except Exception as e:
        print("\n Error in flight_agent:", e)
        flight_data = f"Flight information could not be retrieved due to an error: {e}"
    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content="Flight recommendations have been updated."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
    
def hotel_agent(state: TravelState):
    query = HOTEL_SEARCH_QUERY_TEMPLATE.format(**state["trip_data"])
    hotel_results = asyncio.run(tavily_mcp_search(query))

    # Tavily returns full JSON (scores, ids, long snippets); keep title, url and a short snippet.
    data = parse_mcp_json(hotel_results)
    results = data.get("results", []) if isinstance(data, dict) else []
    hotel_results = "\n".join(
        f"{i}. {r.get('title', '').strip()} | {r.get('url')} | {' '.join((r.get('content') or '').split())[:250]}"
        for i, r in enumerate(results[:5], 1)
    ) or str(hotel_results)[:1500]

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content=f"Found hotel results for query: {query}")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
def weather_agent(state: TravelState):
    city = state["trip_data"]["destination"]
    weather_data = asyncio.run(weather_mcp_current(city))
    
    forcast_data = asyncio.run(weather_mcp_forecast(city))
    return {
        "weather_results": {
            "current": weather_data,
            "forecast": forcast_data
        },
        "messages": [
            AIMessage(content=f"Found weather results for city: {city}")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
def itinerary_agent(state: TravelState):
    # Keep only the first N characters (~4 chars = 1 token) to stay under Groq's 8,000 TPM limit.
    prompt = ITINERARY_USER_TEMPLATE.format(
        user_query=state["user_query"],
        trip_details=json.dumps(state["trip_data"]),
        flight_results=str(state["flight_results"])[:1500],
        hotel_results=str(state["hotel_results"])[:1800],
        weather_results=json.dumps(state["weather_results"])[:1000],
    )
    # max_tokens caps the reply length; Groq counts it toward the 8,000 TPM limit.
    response = llm.invoke([SystemMessage(content=ITINERARY_SYSTEM_PROMPT), HumanMessage(content=prompt)], max_tokens=2000)

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
def final_agent(state: TravelState):
    # Keep only the first N characters (~4 chars = 1 token) to stay under Groq's 8,000 TPM limit.
    final_prompt = FINAL_USER_TEMPLATE.format(
        user_query=state["user_query"],
        trip_details=json.dumps(state["trip_data"]),
        flight_results=str(state["flight_results"])[:1500],
        hotel_results=str(state["hotel_results"])[:1800],
        weather_results=json.dumps(state["weather_results"])[:1000],
        itinerary=str(state["itinerary"])[:4500],
    )
    final_response = llm.invoke([SystemMessage(content=FINAL_SYSTEM_PROMPT), HumanMessage(content=final_prompt)], max_tokens=3000)

    return {
        "messages": [final_response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
travelGraph = StateGraph(TravelState)

travelGraph.add_node("flight_agent", flight_agent)
travelGraph.add_node("hotel_agent", hotel_agent)
travelGraph.add_node("weather_agent", weather_agent)
travelGraph.add_node("itinerary_agent", itinerary_agent)
travelGraph.add_node("final_agent", final_agent)

travelGraph.add_edge(START, "flight_agent")
travelGraph.add_edge("flight_agent", "hotel_agent")
travelGraph.add_edge("hotel_agent", "weather_agent")
travelGraph.add_edge("weather_agent", "itinerary_agent")
travelGraph.add_edge("itinerary_agent", "final_agent")
travelGraph.add_edge("final_agent", END)

DATABASE_URL = get_database_url()

_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)


checkpointer = PostgresSaver(_conn)
checkpointer.setup()

app_graph = travelGraph.compile(checkpointer=checkpointer)


def run_trip(user_query: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = str(uuid.uuid4().hex)
        
    config = {"configurable": {"thread_id": thread_id}}
    
    result = app_graph.invoke({
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "trip_data": extract_prompt_data(user_query),  # extracted once, shared by every agent
        "flight_results": "",
        "hotel_results": "",
        "itinerary": "",
        "llm_calls": 0
    },
        config,
    )
    
    final_answer = result["messages"][-1].content
    return {
        "thread_id": thread_id,
        "final_answer": final_answer,
        "flight_results": result.get("flight_results"),
        "hotel_results": result.get("hotel_results"),
        "weather_results": result.get("weather_results"),
        "itinerary": result.get("itinerary"),
        "llm_calls": result.get("llm_calls", 0)
    }



def stream_trip(user_query: str, thread_id: str | None = None):
    """Yield (node_name, state_update) as each graph node finishes."""
    if not thread_id:
        thread_id = uuid.uuid4().hex

    config = {"configurable": {"thread_id": thread_id}}
    inputs = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "trip_data": extract_prompt_data(user_query),  # extracted once, shared by every agent
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "itinerary": "",
        "llm_calls": 0,
    }

    for chunk in app_graph.stream(inputs, config, stream_mode="updates"):
        for node_name, update in chunk.items():
            yield node_name, update
