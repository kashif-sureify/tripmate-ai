import asyncio

from langchain_core.messages import AIMessage

from mcp_tools.mcp_client import parse_mcp_json, tavily_mcp_search
from prompts import HOTEL_SEARCH_QUERY_TEMPLATE
from state import TravelState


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
