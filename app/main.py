from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import init_db


@asynccontextmanager
async def lifespan(app):
    init_db()
    yield


app = FastAPI(title="Ledger", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "schema_version": 2}
