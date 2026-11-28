from tavily import TavilyClient
from dotenv import load_dotenv, find_dotenv
import os

load_dotenv(find_dotenv())

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def tavily_search(query):
    try:
        response = tavily_client.search(query, max_results=5)
    except Exception as e:
        return f"Tavily search failed: {e}"
    
    raw_results = response.get("results", [])
    results = []
    
    for i, result in enumerate(raw_results, start=1):
        title = result.get("title") or "Unknown"
        url = result.get("url", "")
        snippet = (result.get("content") or "").strip()
        
        results.append(f"{i}. {title}\n{url}\n{snippet}\n")

    return "\n\n".join(results)