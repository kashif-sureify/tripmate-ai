"""Main backend: the functions app.py calls (run, approve, revise, stream a trip).

Where things live:
    state.py       TravelState, initial_state   agents/      one file per agent
    constants.py   AGENT_ORDER                  graph.py     routing + the LangGraph graph (app_graph)
    utils/         llm, db, helpers, serializer prompts.py   all prompts
"""

import json
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from graph import app_graph
from prompts import FINAL_SYSTEM_PROMPT, REVISE_USER_TEMPLATE
from state import initial_state
from utils.llm import llm
from utils.serializers import serialize_result


def run_trip(user_query: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = str(uuid.uuid4().hex)

    config = {"configurable": {"thread_id": thread_id}}

    result = app_graph.invoke(initial_state(user_query), config)

    return serialize_result(result, thread_id)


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
    return serialize_result(result, thread_id)


def revise_trip(thread_id: str, feedback: str):
    """Change a finished plan (e.g. "make the hotels cheaper") without searching again."""
    if not thread_id or not feedback.strip():
        raise ValueError("thread_id and feedback are required to revise a plan.")

    config = {"configurable": {"thread_id": thread_id}}
    values = app_graph.get_state(config).values
    plan = values.get("final_response")
    if not plan or not values.get("guardrail_allowed", True):
        raise ValueError("There is no finished plan on this thread to revise.")

    prompt = REVISE_USER_TEMPLATE.format(
        plan=str(plan)[:4500],
        trip_details=json.dumps(values.get("trip_data", {})),
        change_request=feedback.strip(),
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
    return serialize_result(app_graph.get_state(config).values, thread_id)


def stream_trip(user_query: str, thread_id: str | None = None):
    """Yield (node_name, state_update) as each graph node finishes."""
    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}

    for chunk in app_graph.stream(
        initial_state(user_query), config, stream_mode="updates"
    ):
        for node_name, update in chunk.items():
            yield node_name, update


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
    yield {"event": "result", **serialize_result(result, thread_id)}


def stream_trip_events(user_query: str, thread_id: str | None = None):
    return _stream_events(initial_state(user_query), thread_id or uuid.uuid4().hex)


def stream_resume_events(thread_id: str, approved: bool, feedback: str = ""):
    resume = Command(resume={"approved": approved, "feedback": feedback.strip()})
    return _stream_events(resume, thread_id)
