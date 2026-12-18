import asyncio
import json
from datetime import date, timedelta

from langchain_core.messages import AIMessage

from mcp_tools.mcp_client import kiwi_mcp_all
from state import TravelState
from tools.flight_tool import resolve_location_to_iata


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
