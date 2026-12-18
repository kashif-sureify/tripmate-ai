from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from state import TravelState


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
