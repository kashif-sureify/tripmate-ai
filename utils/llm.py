import os

import httpx
from dotenv import find_dotenv, load_dotenv
from langchain_groq import ChatGroq

load_dotenv(find_dotenv())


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
