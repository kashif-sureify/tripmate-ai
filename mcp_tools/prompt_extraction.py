"""Extract structured trip details (dates, travelers, days, source, destination) from a user's request."""

import json
import os
from datetime import date, timedelta
from typing import Optional

import httpx
from dotenv import load_dotenv, find_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError

load_dotenv(find_dotenv())

# Used when the request does not say.
DEFAULT_START_DATE = date.today() + timedelta(days=1)  # set at import time: tomorrow
DEFAULT_NUM_TRAVELERS = 1
DEFAULT_NUM_DAYS = 3
DEFAULT_SOURCE = "Hyderabad"
DEFAULT_DESTINATION = "Dubai"


class TripPromptData(BaseModel):
    """Trip details pulled out of the user's request. Use null for anything not stated."""

    start_day: Optional[int] = Field(
        None,
        description="Day of the month (1-31) the trip starts, as a number. Null if no exact day is given.",
    )
    start_month: Optional[int] = Field(
        None,
        description="Month number (1-12) the trip starts in, e.g. 3 for March. 'next month' means the month after today's. Null if no month is given.",
    )
    start_year: Optional[int] = Field(
        None,
        description="Year, only if the request writes one explicitly (e.g. 2027). Otherwise null.",
    )
    num_travelers: Optional[int] = Field(
        None,
        description="Number of travelers; 2 for 'couple' or 'honeymoon'. Null if not mentioned.",
    )
    num_days: Optional[int] = Field(
        None, description="Length of the trip in days. Null if not mentioned."
    )
    source: Optional[str] = Field(
        None,
        description="Departure city or country, as written by the user. Null if not mentioned.",
    )
    destination: Optional[str] = Field(
        None,
        description="Destination city or country, as written by the user. Null if not mentioned.",
    )


EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Today is {today}. Extract the trip details from the user's travel request.\n"
            "Only use what the request says; use null for anything it does not say. Do not guess.\n"
            "For the start date return only numbers: start_day, start_month, start_year "
            "(do not build a full date).\n"
            'Example: "starting 20 December" -> start_day=20, start_month=12, start_year=null.\n'
            "Reply with a single JSON object only (no other text) that matches this JSON schema:\n"
            "{schema}",
        ),
        ("human", "{query}"),
    ]
)


def _default_extract_llm():
    # Same IPv4 + timeout settings as backend.py (IPv6 to api.groq.com hangs on some networks).
    http_client = httpx.Client(
        transport=httpx.HTTPTransport(local_address="0.0.0.0"),
        timeout=httpx.Timeout(60.0, connect=10.0),
    )
    return ChatGroq(
        api_key=os.environ["GROQ_API_KEY"],
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        http_client=http_client,
        max_retries=2,
    )


def extract_prompt_data(query: str, llm=None) -> dict:
    """Extract trip details from the user's request as a JSON-serializable dict:

        {
          "start_date": "2026-12-09",   # default: tomorrow (computed at import time)
          "num_travelers": 1,           # default: 1
          "num_days": 3,                # default: 3
          "source": "Hyderabad",        # default: Hyderabad
          "destination": "Dubai"        # default: Dubai
        }

    Anything the request does not say is filled with the defaults above.
    Pass the app's existing `llm` to reuse it; otherwise a small Groq client is created.
    """
    llm = llm or _default_extract_llm()

    # prompt -> llm (JSON mode) -> text, then validate the JSON into TripPromptData
    chain = EXTRACT_PROMPT | llm.bind(response_format={"type": "json_object"}) | StrOutputParser()
    text = chain.invoke(
        {
            "today": date.today().isoformat(),
            "query": query,
            "schema": json.dumps(TripPromptData.model_json_schema()),
        }
    )
    return build_trip_data(json.loads(text))


def build_trip_data(raw: dict | None) -> dict:
    """Turn raw extracted fields (start_day/month/year, num_travelers, ...) into the final trip_data dict.

    Missing or invalid values are replaced by the defaults, so `build_trip_data({})` is all defaults.
    """
    try:
        found = TripPromptData.model_validate(raw or {})
    except ValidationError:
        found = TripPromptData()

    start = DEFAULT_START_DATE
    if found.start_month:
        today = date.today()
        try:
            # Month only -> 1st of that month. No year given -> next future occurrence.
            start = date(
                found.start_year or today.year, found.start_month, found.start_day or 1
            )
            if start < today and not found.start_year:
                start = start.replace(year=today.year + 1)
        except ValueError:  # e.g. 30 February, month 13
            start = DEFAULT_START_DATE
        if start < today:  # explicit past year can't be searched
            start = DEFAULT_START_DATE

    return {
        "start_date": start.isoformat(),
        "num_travelers": max(1, found.num_travelers or DEFAULT_NUM_TRAVELERS),
        "num_days": found.num_days or DEFAULT_NUM_DAYS,
        "source": found.source or DEFAULT_SOURCE,
        "destination": found.destination or DEFAULT_DESTINATION,
    }
