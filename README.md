# Ledger

Ledger is a temporal memory service for chat backends. It preserves original conversations, extracts evidenced facts, follows changes and corrections, and retrieves current or historical context. It uses Python, FastAPI, SQLite FTS5, NumPy, SentenceTransformers MiniLM, and an OpenAI-compatible JSON LLM.

## Run

Use Python 3.11+ and SQLite with FTS5 enabled.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Configure LLM_MODEL, LLM_API_KEY and optionally LLM_BASE_URL.
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

API documentation is available at `http://127.0.0.1:8000/docs`. Set `LEDGER_DB_PATH` to select the SQLite file. MiniLM downloads on first use and is cached in the process. Vectors are normalized 384-dimensional float32 values. The LLM provider must accept `/chat/completions` with JSON object responses. An API key is optional for a local provider.

## Try a real conversation

Run a terminal chat directly against the configured provider and Ledger pipelines. No API server or frontend is required:

```bash
LEDGER_DB_PATH=ledger-chat-test.db .venv/bin/python -m app.chat --user demo
```

This keeps trial conversations in a separate SQLite database. The client reads your existing `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`). For Groq, the base URL is `https://api.groq.com/openai/v1`; select a model available to your account. Each turn retrieves Ledger context, asks the provider for a conversational reply, saves the original exchange, processes memories, and refreshes affected profiles. The first embedding call may download MiniLM. A turn makes several provider calls, so provider rate limits can apply.

Try these turns in order:

```text
I work at Google.
I left Google and joined Microsoft. Microsoft is my only current employer.
/new
Which company do I currently work at?
Where did I work before Microsoft?
/memories
```

The expected current employer is Microsoft and previous employer is Google. `/new` starts a fresh session while retaining the same user's database memory. Normal chat shows your messages and assistant replies without save confirmations or startup diagnostics. Add `--show-context` to inspect the retrieved evidence and memory-save details. `/memories` inspects facts, history, corrections, sources, and graph links. `/retry ID` retries a failed memory write without generating another assistant reply. `/exit` quits. Restart with the same database path and `--user demo` to verify memory survives a process restart; use a different `--user` to check isolation.

Successful memory saves are silent during normal chat. A failed save or incomplete memory produces a brief warning with `/retry ID`; detailed errors and successful save confirmations are available with `--show-context`. An assistant acknowledgment does not prove its facts were stored. Inspect `/memories` when needed. This client exercises the same library pipelines as the API.

## Write facts

```bash
curl -X POST http://127.0.0.1:8000/turns \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u","session_id":"s","client_turn_id":"turn-1","user_message":"I work at Google.","assistant_message":"Understood."}'
```

Both original messages are saved first. Only user text supports facts; the assistant reply and recent conversation help resolve references. Fact extraction produces subject, attribute, kind, evidence, and optional temporal boundaries. Each date requires an exact source quote. Extraction gets one corrective retry for malformed output or evidence validation failures, with the original source and validation feedback. Quotes must still match the source literally, including casing and typos; retries never relax evidence checks. Provider/network failures do not trigger this validation retry. Extraction distinguishes new assertions, real-world transitions, and explicit corrections before relationship matching; a comparison cannot turn a transition into a retraction. Versions must share an entity and attribute. Present-tense wording does not establish a start date.

Matching combines subject/attribute, up to 20 vector candidates, lexical candidates, graph neighbors, and version chains. The LLM classifies each candidate as NEW, DUPLICATE, UPDATES, CORRECTS, EXTENDS, CONTRADICTS, or UNRELATED. Decisions, source ownership, date ordering, evidence quotes, and IDs are validated before writes. New facts from the same turn participate in comparisons through temporary IDs.

Changes have distinct meanings:

- **UPDATES**: real-world change. Google becomes supported history when Microsoft replaces it. A missing transition date stays null.
- **CORRECTS**: the earlier claim was incorrect. “I never worked at Google; I meant Amazon” retracts Google, preserving its audit trail.
- **EXTENDS**: compatible detail. Two simultaneous jobs remain valid.
- **CONTRADICTS**: unresolved claims become disputed. Neither is presented as established truth.
- **DUPLICATE**: attach another source without inserting another fact. Different periods or events are not duplicates.

`source_at` optionally records the original timestamp of an imported message. Receipt time remains `messages.created_at`; old imports cannot replace newer knowledge as if they were new events. Extraction and comparison are semantic LLM operations, with conservative validation rather than keyword rules.

The response has `turn_id`, message IDs, `status`, `error`, `profile_refresh_needed`, and `profile_error`. A saved turn can return HTTP 200 with `status: failed`; original messages remain, while chunks and memory mutations roll back together. Retry with:

```bash
curl -X POST 'http://127.0.0.1:8000/turns/1/process?user_id=u'
```

Supply `client_turn_id` for idempotent retries. Reusing it for the same user returns the original turn regardless of different supplied text. IDs are scoped per user. Completed turn retries can rebuild dirty profiles without re-extracting facts.

## Search and context

```bash
curl -X POST http://127.0.0.1:8000/memories/search \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u","query":"Where did I work before Microsoft?","top_k":5}'

curl -X POST http://127.0.0.1:8000/memories/search \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u","query":"My employer","as_of":"2023-06-01"}'

curl -X POST http://127.0.0.1:8000/context \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u","session_id":"s","query":"What am I working on?","max_characters":12000}'
```

A schema-validated LLM query plan selects subject, topic, current state, history, valid-time interval, event, or audit, plus optional reference events and recorded-time cutoff. Historical intent works automatically; `include_history` is optional. `include_history: true` includes history; false explicitly requests current facts unless an explicit date/range is supplied.

Search accepts `as_of` (valid-time point), `time_from` / `time_to` (exclusive end), and `recorded_as_of` (what Ledger knew then). Date-only inputs mean midnight UTC; timestamps require an explicit timezone. Point and range controls cannot be combined. Never substitute recorded time for valid time.

Retrieval combines normalized vector similarity, FTS5 BM25, entity matching, and bounded graph traversal using Reciprocal Rank Fusion (`sum(1 / (60 + rank))`). Raw vector and BM25 scores are not added together. Temporal eligibility is applied before candidate ranking. Known period matches precede uncertain date coverage, supported facts precede disputed claims, and explicit facts precede inferences. Relative history follows version transitions. Missing dates produce uncertainty rather than invented employment years.

Responses contain `plan`, `state_token`, `memories`, `conflicts`, `audit`, `chunks`, `warnings`, and `incomplete_turn_ids`. The latter lists up to ten recent failed processing turns for this user; a corresponding warning says that saved current facts may be outdated. Memory inspection also exposes `failed_turn_ids`. At most `top_k` structured results are returned across the three result groups. Each memory carries version IDs, temporal fields, truth state, confidence where supplied, inference and verification labels, evidence excerpts, and graph relationships. A graph edge is provenance, not proof that its endpoint is currently valid. Retracted claims appear only with `include_retracted: true` and an audit query plan; they are never evidence that an event happened. Inspection can show them independently of search.

Raw chunk search remains separate. Chunks are unverified statements, and chunks linked to retracted/deleted facts are withheld. Current retrieval also withholds chunks linked to outdated facts. Exact evidence spans remove content already covered by selected memories; residual original text can remain searchable. Word overlap does not decide coverage. A mixed chunk containing an invalid claim may be withheld conservatively.

`/context` prioritizes warnings, current static profile, relevant structured facts with time/evidence/relationships, current dynamic profile, remaining excerpts, and recent session messages. It always retains the query and respects `max_characters`. Old corrections and already-covered user messages are withheld from recent conversation. Profiles and later messages are withheld for recorded-time queries. A snapshot token rejects context assembly if memory changed between retrieval and assembly. All context is explicitly labeled untrusted data; your chat backend should enforce the same instruction boundary.

## Consolidation and profiles

```bash
python -m app.refresh u
python -m app.refresh u --full-profile
curl -X POST http://127.0.0.1:8000/refresh/u
curl -X POST 'http://127.0.0.1:8000/profile/u/refresh?full=true'
```

Refresh acknowledges expired temporary facts, merges genuine duplicates, reviews source-backed contradictions, creates cautious inferences, invalidates unsupported inferences, and refreshes affected profile sections. It does not create a scheduler; invoke it through your existing job runner.

Duplicate merges retain original records, source evidence, version references, and graph audit history. Different temporal/event identities cannot merge. Consolidation rotates through batches so repeated runs can review larger stores. Contradictions remain disputed unless quoted sources support a correction, transition, or compatibility; recency alone never selects a winner. Snapshot checks and SQLite transactions prevent stale LLM decisions overwriting newer user changes. Expiry maintenance is committed separately and remains effective if LLM consolidation fails; merges, resolutions, and inferences commit together.

An inference requires at least two distinct current original facts backed by at least two original user messages. It retains DERIVES links, evidence, confidence, and inherited explicit expiry. Unsupported inferences become retracted audit records. Inferences cannot override explicit user statements and are excluded from profile summaries.

Profiles are cached by `(user_id, kind, attribute)`. Changes dirty only affected sections. Refresh rebuilds each dirty section from supported, currently valid original facts with recoverable sources and validates summary citations. Dirty or temporally stale sections are immediately withheld; unrelated sections remain available. Scheduled starts, ends, and expiries invalidate a cached section at read time. `full=true` rebuilds every section, including removal of invalid content.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service and schema version |
| `POST /turns` | Save and process an original exchange |
| `POST /turns/{turn_id}/process?user_id=...` | Retry extraction or profile refresh |
| `POST /memories/search` | Planned temporal hybrid retrieval |
| `POST /context` | Bounded context for your chat LLM |
| `GET /memories/{user_id}?include_history=true&include_retracted=true` | Facts, revisions, evidence, and graph inspection |
| `DELETE /memories/{memory_id}?user_id=...` | Soft-delete a fact and invalidate dependent inferences |
| `GET /profile/{user_id}` | Current clean sections, dirty flags, and errors |
| `POST /profile/{user_id}/refresh?full=true` | Rebuild affected or all sections |
| `POST /refresh/{user_id}?full_profile=true` | Consolidate and rebuild profiles |

Invalid requests return 422, missing scoped records return 404, and failed query planning returns 502. Turn processing failures remain retryable turn records. Deletion reports `source_content_deleted: false`: original messages remain stored. This is not a source-erasure API. Deleted facts and their linked chunks are withheld from retrieval, but full erasure also requires conversation content and backup management.

## Verify

```bash
python -m unittest discover -v
python -m compileall -q app tests
```

Tests use deterministic embeddings, mocked LLM decisions, HTTP boundary mocks, FastAPI's test client, temporary databases, and real SQLite FTS5. They exercise all twenty scenarios in the rewrite plan, plus malformed output, missing evidence, empty stores, historical corrections, profile expiry, API retries, and parallel processing. No live provider or model download is required. See [architecture and schema](docs/architecture.md).

## Operational limits

Ledger has no authentication layer. Bind `user_id` to your authenticated backend and restrict network access. Queries and SQL triggers enforce ownership but do not authenticate callers. The configured LLM receives supplied source text and candidate facts; embeddings run locally after download.

Use one application worker per database. Writes serialize within a process; optimistic snapshots protect across processes and background refreshes. No model/network call holds a SQLite transaction. Vector retrieval scans a user's records linearly. Write comparisons fail clearly if their candidate union exceeds 100 facts rather than silently dropping candidates. Query retrieval is bounded to 80 candidates per primary method, two graph hops / 160 expanded candidates, and 20 final structured results. Consolidation uses up to 16 facts and eight conflict pairs per run; a cursor rotates supported-fact batches. Profile sections use up to 100 facts / 24,000 fact characters and 1,200 summary characters. Character budgets bound context size; they are not exact model-token counts.

Mocked tests verify program behavior and contracts. Semantic extraction, relationship classification, and summarization quality still depend on your configured LLM and should be evaluated on your own conversations. Unknown dates and insufficient evidence remain explicit limitations in returned results.
