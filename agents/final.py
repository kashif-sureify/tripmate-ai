import json

from langchain_core.messages import HumanMessage, SystemMessage

from prompts import FINAL_SYSTEM_PROMPT, FINAL_USER_TEMPLATE
from state import TravelState
from utils.llm import llm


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
