from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from app.context import build_context
from app.db import init_db, save_turn
from app.memories import delete_memory, inspect_memories, process_turn
from app.models import ContextRequest, Identifier, SearchRequest, TurnRequest
from app.profile import get_profile, refresh_profile
from app.refresh import refresh_user
from app.search import search_memories


@asynccontextmanager
async def lifespan(app):
    init_db()
    yield


app = FastAPI(title="Ledger", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "schema_version": 2}


def process_and_refresh(turn_id, user_id):
    result = process_turn(turn_id, user_id)
    profile = refresh_profile(user_id) if result["status"] == "done" else get_profile(user_id)
    return result | {
        "profile_refresh_needed": profile["refresh_needed"],
        "profile_error": profile["error"],
    }


@app.post("/turns")
def create_turn(request: TurnRequest):
    turn = save_turn(request)
    return process_and_refresh(turn["turn_id"], request.user_id)


@app.post("/turns/{turn_id}/process")
def retry_turn(turn_id: int, user_id: Identifier = Query()):
    try:
        return process_and_refresh(turn_id, user_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/memories/search")
def search(request: SearchRequest):
    try:
        return search_memories(request)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=str(error)[:1000]) from error


@app.post("/context")
def context(request: ContextRequest):
    try:
        return build_context(request)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=str(error)[:1000]) from error


@app.get("/memories/{user_id}")
def memories(user_id: Identifier, include_history: bool = False, include_retracted: bool = False):
    return inspect_memories(user_id, include_history, include_retracted)


@app.get("/graph", response_class=HTMLResponse)
def memory_graph_page():
    return HTMLResponse((Path(__file__).parent / "graph.html").read_text())


@app.get("/api/graph/{user_id}")
def memory_graph(user_id: Identifier):
    return inspect_memories(user_id, include_history=True, include_retracted=True)


@app.delete("/memories/{memory_id}")
def remove_memory(memory_id: int, user_id: Identifier = Query()):
    try:
        result = delete_memory(memory_id, user_id)
        profile = refresh_profile(user_id)
        return result | {
            "profile_refresh_needed": profile["refresh_needed"],
            "profile_error": profile["error"],
        }
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/profile/{user_id}")
def profile(user_id: Identifier):
    return get_profile(user_id)


@app.post("/profile/{user_id}/refresh")
def rebuild_profile(user_id: Identifier, full: bool = False):
    return refresh_profile(user_id, full)


@app.post("/refresh/{user_id}")
def consolidate(user_id: Identifier, full_profile: bool = False):
    return refresh_user(user_id, full_profile)
