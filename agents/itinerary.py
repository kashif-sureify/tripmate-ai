import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from prompts import ITINERARY_USER_TEMPLATE
from state import TravelState
from utils.llm import llm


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
