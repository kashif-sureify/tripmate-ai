# TripMate AI

A multi-agent travel planner. You describe a trip in plain text, a supervisor decides which agents are needed (flights, hotels, weather, budget), an itinerary agent writes a draft, you review it, and a final agent produces the finished plan. The page shows which agent is running while it works, and you can ask for changes after the plan is ready.

**Stack:** FastAPI · LangGraph · Groq (`openai/gpt-oss-120b`) · MCP tools (Kiwi.com, Tavily, a custom Weather server) · PostgreSQL (LangGraph checkpoints)

## How it works

![Architecture of TripMate AI as built: user, web UI, FastAPI, LangGraph workflow, MCP tools, external services, PostgreSQL and code map](docs/architecture.png)

The diagram shows the system as it is implemented. The boxes inside the LangGraph panel are the real node names in `graph.py` and `agents/`. The editable source is [docs/architecture.svg](docs/architecture.svg).

- **Guardrail:** the supervisor first checks that the request is about travel. If it is not, the graph ends with a short message. If the check itself fails, the request is allowed.
- **Supervisor:** one LLM call chooses which agents to run and fills in `trip_data` (start date, travelers, days, source, destination) and `trip_constraints` (budget, style, special preferences). Missing values fall back to defaults: tomorrow, 1 traveler, 3 days, Hyderabad to Dubai.
- **Specialists:** only the chosen agents run, one at a time, in a fixed order (flight, hotel, weather, budget). Flights are a round trip from Kiwi.com (the price is the total for all travelers), hotels come from Tavily, and weather is the current conditions plus the next 3 days.
- **Itinerary and human review:** the itinerary agent always runs. The graph then pauses at `human_approval`. You approve the draft, or reject it with feedback, and the final agent writes the finished plan.
- **Changes after the final plan:** the "Want something changed?" box calls `revise_trip`. It rewrites the plan with one LLM call and does not search again.
- **Live progress:** the streaming endpoints send one JSON line per step (`running`, `done`, `waiting`, `plan`, `result`), which the page turns into the agent chips.
- **State:** every thread is saved to PostgreSQL after each step, so the graph can pause for approval and resume later.

## Project layout

```
app.py                      FastAPI app and the HTTP endpoints
backend.py                  Main backend: run_trip, resume_travel_agent, revise_trip, stream_*_events
graph.py                    Routing and the LangGraph graph (app_graph)
state.py                    TravelState and initial_state
constants.py                AGENT_ORDER
prompts.py                  All prompts
agents/                     One file per agent (supervisor, flight, hotel, weather, budget,
                            itinerary, human_approval, final, guardrail_blocked)
utils/
  llm.py                    Groq client
  db_config.py              Database URL and the Postgres checkpointer
  helper.py                 llm_text, json_from_llm
  serializers.py            Turns a graph result into the API response
mcp_tools/
  mcp_client.py             MCP client for Kiwi, Tavily, Weather and AviationStack
  custom_weather_mcp_server.py   FastMCP weather server (get-weather, get-forecast)
  prompt_extraction.py      Turns extracted trip fields into trip_data with defaults
tools/                      Airport lookup (city to IATA code)
templates/, static/         Web page
docs/                       Architecture diagram
docker-compose.yml          psql tool and an optional local Postgres
test.py                     Prints each node as it finishes (command line)
```

## Requirements

- Python 3.11 and [uv](https://docs.astral.sh/uv/)
- A PostgreSQL database (the Render database from the Database section, or a local one)
- API keys: [Groq](https://console.groq.com/), [Tavily](https://tavily.com/), [WeatherAPI.com](https://www.weatherapi.com/). Kiwi.com needs no key.

## Setup

**1. Install dependencies**

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

**2. Configure environment**

Create a `.env` file in the project root. It is git-ignored, so never commit it.

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq API key |
| `GROQ_MODEL` | Optional. Defaults to `openai/gpt-oss-120b` |
| `DATABASE_URL` | PostgreSQL connection string (see Database) |
| `TAVILY_API_KEY` | Hotel search through the Tavily MCP server |
| `WEATHER_API_KEY` | WeatherAPI.com key, used by the custom weather MCP server |
| `AVIATIONSTACK_API_KEY` | Optional. Only for the AviationStack MCP server, which the graph does not use |

**3. Run the app**

```bash
python app.py
```

Open http://127.0.0.1:8000.

To try the graph without the web page, run `python test.py`. It asks for a trip and prints each node as it finishes.

## Using the page

1. Describe the trip and click **Generate Draft**. The chips show the supervisor's plan and which agent is running.
2. Read the draft. Click **Approve & Generate Final**, or type feedback and click **Revise Using Feedback**.
3. On the final plan, use **Want something changed?** to adjust it, **Copy** or **Download PDF** to keep it, or **New Trip** to start over.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/travel/stream` | Start a trip. Streams progress, ends with the draft and `requires_approval: true` |
| POST | `/api/travel/approve/stream` | Approve or revise the draft. Streams progress, ends with the final plan |
| POST | `/api/travel/revise` | Change a finished plan. Returns the updated plan |
| POST | `/api/travel` | Start a trip without streaming |
| POST | `/api/travel/approve` | Approve or revise without streaming |
| GET | `/health` | Liveness check |

**Start a trip**

```bash
curl -N -X POST http://127.0.0.1:8000/api/travel/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Plan a 4 day Goa trip from Delhi for 2 people, mid-range budget"}'
```

The response is one JSON object per line. Every line has an `event`:

| Event | Meaning |
|---|---|
| `thread` | The `thread_id` for this trip. Keep it for the next calls. |
| `running`, `done`, `waiting` | An agent started, finished, or paused for your review (`agent` has its name) |
| `plan` | The supervisor's choice: `selected_agents`, `supervisor_reasoning`, `guardrail_allowed` |
| `result` | The last line. It holds `answer`, `requires_approval`, `itinerary`, `budget_results`, `flight_results`, `hotel_results`, `weather_results`, `llm_calls` and more. |
| `error` | Something failed. `error` has the message. |

**Approve or revise**

```bash
curl -N -X POST http://127.0.0.1:8000/api/travel/approve/stream \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "<thread_id>", "approved": false, "feedback": "Cheaper hotels please"}'
```

When `approved` is `false`, `feedback` is required.

**Change a finished plan**

```bash
curl -X POST http://127.0.0.1:8000/api/travel/revise \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "<thread_id>", "feedback": "Add a beach day"}'
```

## Database (Docker)

Put the Render **External Database URL** in `.env` as `DATABASE_URL=...`.

- Remote psql shell: `docker compose run --rm psql`
- One-off query: `docker compose run --rm psql -c "SELECT version();"`
- Optional local Postgres (port 5433): `docker compose --profile local up -d db`

The app creates its checkpoint tables on startup.

## Notes

- **Groq free tier is 8,000 tokens per minute.** One plan uses about 8,000, and each change request about 5,000. Prompts are size-capped, but two requests in a row can still return a 413 or 429. Wait a minute and try again.
- **Changes after the final plan only rewrite the text.** They do not search again, so a new destination or new dates need a new trip.
- **Weather covers the current conditions and the next 3 days.** That is all the free WeatherAPI plan returns.
- **Flights use airport codes looked up from the city name.** A place the lookup does not know can map to the wrong airport, so check the route in the flight line.
- **Every new request starts a new thread**, and old threads are not cleaned up from the database.
- **The Tavily key is part of the MCP URL.** Do not share MCP HTTP logs.
- **Questions go to Groq, Tavily, Kiwi.com and WeatherAPI.com**, so avoid personal details in them.
