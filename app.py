from pathlib import Path
import traceback
import uvicorn
import nest_asyncio

import json
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    run_trip,
    resume_travel_agent,
    revise_trip,
    stream_trip_events,
    stream_resume_events,
)

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="TripMate AI",
    description="LangGraph Multi-Agent Travel Planner with FastAPI Frontend",
    version="2.0.0"
)
nest_asyncio.apply()


app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)



class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None
    
class RevisionRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    feedback: str = Field(min_length=1)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = ""
    




@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"v": int(max(f.stat().st_mtime for f in (BASE_DIR / "static").iterdir()))}  # busts the browser cache when JS/CSS change
    )


@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty."
                }
            )

        result = run_trip(
            user_query=user_message,
            thread_id=request_data.thread_id
        )

        return JSONResponse(content={"success": True, **result})

    except Exception as e:
        print("ERROR:", e)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.post("/api/travel/approve")
async def approve_travel_plan(request_data: ApprovalRequest):
    try:
        if not request_data.approved and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft."
                }
            )
        result = resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback
        )
        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )
    except Exception as e:
        print("APPROVAL ERROR:", e)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

def _stream_response(events):
    """Send each event as one JSON line, so the browser can show progress live."""

    def lines():
        try:
            for event in events:
                yield json.dumps(event, default=str) + "\n"
        except Exception as e:
            traceback.print_exc()
            yield json.dumps({"event": "error", "error": str(e)}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/api/travel/stream")
def travel_planner_stream(request_data: TravelRequest):
    message = request_data.message.strip()
    if not message:
        return JSONResponse(
            status_code=400, content={"success": False, "error": "Message cannot be empty."}
        )
    return _stream_response(stream_trip_events(message))


@app.post("/api/travel/approve/stream")
def approve_travel_plan_stream(request_data: ApprovalRequest):
    if not request_data.approved and not request_data.feedback.strip():
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Please provide revision feedback when rejecting the draft."},
        )
    return _stream_response(
        stream_resume_events(
            request_data.thread_id, request_data.approved, request_data.feedback
        )
    )


@app.post("/api/travel/revise")
async def revise_travel_plan(request_data: RevisionRequest):
    try:
        result = revise_trip(request_data.thread_id, request_data.feedback)
        return JSONResponse(content={"success": True, **result})
    except ValueError as e:  # no finished plan on this thread
        return JSONResponse(status_code=400, content={"success": False, "error": str(e)})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AI Travel Planner API is running",
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
            "plan_revision",
        ]
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})



if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )