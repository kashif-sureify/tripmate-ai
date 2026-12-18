from datetime import date

from langchain_core.messages import AIMessage

from constants import AGENT_ORDER
from mcp_tools.prompt_extraction import build_trip_data
from prompts import GUARDRAIL_SYSTEM_PROMPT, SUPERVISOR_SYSTEM_PROMPT
from state import TravelState, empty_constraints
from utils.helper import json_from_llm, llm_text


def _check_guardrail(query: str) -> tuple[bool, str, int]:
    """Ask the LLM if the request is about travel.

    Returns (allowed, reason, llm_calls_used). If the check fails it allows the request.
    """
    guardrail_prompt = GUARDRAIL_SYSTEM_PROMPT.format(query=query)

    try:
        guardrail_raw = llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = json_from_llm(guardrail_raw)
        allowed = guardrail_result.get("allowed", True)
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
        return allowed, guardrail_reason, 1
    except Exception as e:
        print(f"Guardrail fallback used: {e}")
        return True, "Guardrail validation fallback allowed the request.", 0


def _plan_agents(query: str) -> tuple[dict, int]:
    """Ask the LLM which agents to run and what the trip is.

    Returns (state fields, llm_calls_used). If the call fails it runs every agent with default trip data.
    """
    supervisor_prompt = SUPERVISOR_SYSTEM_PROMPT.format(
        query=query, today=date.today().isoformat()
    )

    try:
        supervisor_raw = llm_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = json_from_llm(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [agent for agent in AGENT_ORDER if agent in requested_agents]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")
        constraints = empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            for key in constraints:  # keep only the known fields
                if parsed_constraints.get(key):
                    constraints[key] = parsed_constraints[key]

        # Trip facts come from the same LLM call (no separate extraction call).
        trip_data = build_trip_data(parsed.get("trip_data"))

        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_calls_used = 1
    except Exception as e:
        print(f"Supervisor agent failed: {e}")
        selected_agents = AGENT_ORDER.copy()
        constraints = empty_constraints()
        trip_data = build_trip_data({})
        reasoning = "Supervisor agent failed, defaulting to all agents in order."
        llm_calls_used = 0

    plan = {
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "trip_data": trip_data,
        "supervisor_reasoning": reasoning,
    }
    return plan, llm_calls_used


def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    allowed, guardrail_reason, used = _check_guardrail(query)
    llm_calls += used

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
            "trip_constraints": empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(
                    content=f"Guardrail allowed: {allowed}. Reason: {guardrail_reason}"
                )
            ],
            "llm_calls": llm_calls,
        }

    plan, used = _plan_agents(query)

    return {
        "guardrail_allowed": allowed,
        "guardrail_reason": guardrail_reason,
        **plan,
        "messages": [
            AIMessage(content=f"Supervisor reasoning: {plan['supervisor_reasoning']}")
        ],
        "llm_calls": llm_calls + used,
    }
