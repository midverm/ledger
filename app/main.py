from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from app.context import build_context
from app.db import init_db, save_turn
from app.memories import delete_memory, inspect_memories, process_turn
from app.models import ContextRequest, Identifier, SearchRequest, TurnRequest
from app.search import search_memories


@asynccontextmanager
async def lifespan(app):
    init_db()
    yield


app = FastAPI(title="Ledger", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "schema_version": 2}


@app.post("/turns")
def create_turn(request: TurnRequest):
    turn = save_turn(request)
    return process_turn(turn["turn_id"], request.user_id)


@app.post("/turns/{turn_id}/process")
def retry_turn(turn_id: int, user_id: Identifier = Query()):
    try:
        return process_turn(turn_id, user_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/memories/{user_id}")
def memories(user_id: Identifier, include_history: bool = False, include_retracted: bool = False):
    return inspect_memories(user_id, include_history, include_retracted)


@app.delete("/memories/{memory_id}")
def remove_memory(memory_id: int, user_id: Identifier = Query()):
    try:
        return delete_memory(memory_id, user_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/memories/search")
def search(request: SearchRequest):
    return search_memories(request)


@app.post("/context")
def context(request: ContextRequest):
    return build_context(request)
