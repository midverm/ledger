# Ledger

Temporal memory backend for LLM chat apps. It stores every conversation, extracts facts from what the user says (each backed by an evidence quote), and tracks how those facts change over time — updates, corrections, contradictions — so your backend can retrieve current or historical context on demand.

Built with Python, FastAPI, SQLite (FTS5), NumPy, and SentenceTransformers (MiniLM embeddings). The LLM can be any OpenAI-compatible chat endpoint that returns JSON.

## Run

Needs Python 3.11+ and SQLite with FTS5 enabled.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set LLM_MODEL, LLM_API_KEY, optionally LLM_BASE_URL
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

API docs at `http://127.0.0.1:8000/docs`. Set `LEDGER_DB_PATH` to choose the database file (default in `.env.example`: `ledger.db`). MiniLM downloads on first use.

## Try it without the server

A terminal chat client using the same pipelines — no API server needed:

```bash
LEDGER_DB_PATH=ledger-chat-test.db .venv/bin/python -m app.chat --user demo
```

Try:

```text
I work at Google.
I left Google and joined Microsoft.
Which company do I currently work at?   -> Microsoft
Where did I work before Microsoft?      -> Google
/memories
```

Commands: `/new` (new session, same memory), `/memories` (inspect facts), `/retry ID` (retry a failed save), `/exit`. Add `--show-context` to see retrieved evidence.

## How it works

- **Write** — `POST /turns` saves the original exchange first, then extracts facts from the user message only. Each fact must cite an exact quote from the source. New facts are classified against existing ones as new, duplicate, update (the world changed), correction (the earlier claim was wrong), extension, or contradiction.
- **Search** — `POST /memories/search` runs a planned hybrid retrieval: vector similarity + FTS5 keyword search + graph traversal, fused with Reciprocal Rank Fusion. Supports point-in-time queries (`as_of`, `time_from`/`time_to`) and "what did Ledger know then" (`recorded_as_of`).
- **Context** — `POST /context` returns bounded, ready-to-use context for your LLM: user profile, relevant facts with evidence and dates, and recent messages.
- **Refresh** — `POST /refresh/{user_id}` (or `python -m app.refresh <user>`) merges duplicates, reviews contradictions, creates cautious inferences, and rebuilds profiles. Ledger has no scheduler — call it from your own job runner.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service and schema version |
| `POST /turns` | Save and process an exchange |
| `POST /turns/{id}/process?user_id=...` | Retry a failed turn |
| `POST /memories/search` | Temporal hybrid search |
| `POST /context` | Bounded context for your chat LLM |
| `GET /memories/{user_id}` | Inspect facts, revisions, evidence |
| `GET /graph` | Browser visualization of a user's memory graph |
| `DELETE /memories/{id}?user_id=...` | Soft-delete a fact |
| `GET /profile/{user_id}` · `POST /profile/{user_id}/refresh` | Cached user profile |
| `POST /refresh/{user_id}` | Consolidate and rebuild profiles |

Full request/response details are in the API docs at `/docs`; architecture and schema notes are in [docs/architecture.md](docs/architecture.md).

## Verify

```bash
python -m unittest discover -v
python -m compileall -q app tests
```

Tests use mocked LLM decisions and deterministic embeddings — no live provider or model download required.

## Limits

- No authentication layer: bind `user_id` to your authenticated backend and restrict network access.
- One app worker per database file.
- Extraction quality depends on your configured LLM. Unknown dates and weak evidence are reported as uncertainty, never guessed.
