import json
import re
from collections import defaultdict

from app import embeddings, llm
from app.db import failed_turn_ids, get_connection, now, state_token
from app.memories import evidence_for, graph_links, public_memory
from app.models import QueryPlan, timestamp
from app.temporal import current, historical, temporal_match

RRF_K = 60
CANDIDATE_LIMIT = 80


def plan_query(request, database):
    subjects = [
        row[0]
        for row in database.execute(
            "SELECT DISTINCT subject FROM memories WHERE user_id=?", (request.user_id,)
        )
    ]
    attributes = [
        row[0]
        for row in database.execute(
            "SELECT DISTINCT attribute FROM memories WHERE user_id=?", (request.user_id,)
        )
    ]
    plan = llm.complete(
        QueryPlan,
        'Plan memory retrieval by meaning. Resolve the subject to supplied entity names (the speaker is "user"). '
        "Identify attribute and useful search terms. current means current state, history includes supported past "
        "facts (including ever questions), at_time selects valid-time overlap, event selects occurrences. "
        "Use known_at ONLY for what was known/believed/recorded by a time, not for real-world dates. "
        "For a calendar year use [Jan 1, Jan 1 next year). A point date uses time_from with no time_to. "
        "Resolve relative times using the supplied current date. For employment preceding Microsoft, set "
        'reference="Microsoft", reference_relation="before", mode="history"; this follows version links. '
        "Do not infer missing memory dates or use lexical trigger rules. Preserve uncertainty. "
        "Audit may inspect incorrect claims, but retracted claims are never evidence that an event happened.",
        {"query": request.query, "now": now(), "subjects": subjects, "attributes": attributes},
    )
    values = plan.model_dump()
    if request.as_of:
        values.update(mode="at_time", time_from=request.as_of, time_to=None)
    elif request.time_from or request.time_to:
        values.update(mode="at_time", time_from=request.time_from, time_to=request.time_to)
    elif request.include_history is True:
        values["mode"] = "history" if plan.mode in ("current", "general") else plan.mode
    elif request.include_history is False:
        values.update(
            mode="current", reference=None, reference_relation=None, time_from=None, time_to=None
        )
    if request.recorded_as_of:
        values["known_at"] = request.recorded_as_of
    return QueryPlan.model_validate(values)


def load_memories(database, user_id, known_at=None):
    rows = [
        dict(row)
        for row in database.execute(
            "SELECT * FROM memories WHERE user_id=? ORDER BY id", (user_id,)
        )
    ]
    if not known_at:
        return rows
    result = []
    for row in rows:
        if row["deleted_at"] or row["recorded_at"] > known_at:
            continue
        revision = database.execute(
            """SELECT payload FROM memory_revisions WHERE memory_id=? AND user_id=?
            AND changed_at<=? ORDER BY revision DESC LIMIT 1""",
            (row["id"], user_id, known_at),
        ).fetchone()
        if revision:
            result.append(json.loads(revision["payload"]) | {"embedding": row["embedding"]})
    return result


def vector_candidates(rows, vector, limit=CANDIDATE_LIMIT):
    return [row["id"] for row, score in embeddings.rank_rows(rows, vector, limit) if score >= 0.2]


def fts_query(text):
    return " OR ".join(
        '"' + word.replace('"', '""') + '"'
        for word in dict.fromkeys(re.findall(r"\w+", text))
        if len(word) > 1
    )


def keyword_candidates(database, user_id, text, table="memories", limit=CANDIDATE_LIMIT):
    if table not in ("memories", "chunks"):
        raise ValueError("Invalid search table")
    query = fts_query(text)
    if not query:
        return []
    return [
        row["id"]
        for row in database.execute(
            f"""SELECT m.id FROM {table}_fts
        JOIN {table} m ON m.id={table}_fts.rowid WHERE {table}_fts MATCH ? AND m.user_id=?
        ORDER BY bm25({table}_fts),m.id LIMIT ?""",
            (query, user_id, limit),
        )
    ]


def entity_candidates(rows, plan):
    if not plan.subject and not plan.attribute:
        return []
    return [
        row["id"]
        for row in rows
        if (not plan.subject or row["subject"].casefold() == plan.subject.casefold())
        and (not plan.attribute or row["attribute"].casefold() == plan.attribute.casefold())
    ]


def expand_graph(seed_ids, links, allowed_ids, depth=2, limit=160):
    adjacency = defaultdict(set)
    for link in links:
        if link["relation"] not in ("UPDATES", "CORRECTS", "EXTENDS", "DERIVES", "CONTRADICTS"):
            continue
        a, b = link["from_memory_id"], link["to_memory_id"]
        adjacency[a].add(b)
        adjacency[b].add(a)
    seen = set(seed_ids)
    frontier = list(seed_ids)
    result = []
    for _ in range(depth):
        following = []
        for memory_id in frontier:
            for neighbor in sorted(adjacency[memory_id]):
                if neighbor in seen or neighbor not in allowed_ids:
                    continue
                seen.add(neighbor)
                result.append(neighbor)
                following.append(neighbor)
                if len(result) >= limit:
                    return result
        frontier = following
    return result


def reciprocal_rank_fusion(rankings):
    scores = defaultdict(float)
    methods = defaultdict(list)
    for method, ids in rankings.items():
        for rank, memory_id in enumerate(dict.fromkeys(ids), 1):
            scores[memory_id] += 1 / (RRF_K + rank)
            methods[memory_id].append(method)
    return scores, methods


def reference_chain(rows, links, plan):
    if not plan.reference:
        return None
    query = plan.reference.casefold()
    anchors = {
        row["id"]
        for row in rows
        if query in row["fact"].casefold()
        and (not plan.subject or row["subject"].casefold() == plan.subject.casefold())
        and (not plan.attribute or row["attribute"].casefold() == plan.attribute.casefold())
        and row["truth_state"] != "retracted"
    }
    if not anchors:
        return set()
    adjacency = defaultdict(set)
    for link in links:
        if (
            link["relation"] != "UPDATES"
            or link["resolved_at"]
            and (not plan.known_at or link["resolved_at"] <= timestamp(plan.known_at))
        ):
            continue
        origin, target = link["from_memory_id"], link["to_memory_id"]
        if plan.reference_relation == "before":
            adjacency[origin].add(target)
        else:
            adjacency[target].add(origin)
    seen = set(anchors)
    frontier = list(anchors)
    result = set()
    while frontier:
        memory_id = frontier.pop()
        for other in adjacency[memory_id]:
            if other not in seen:
                seen.add(other)
                result.add(other)
                frontier.append(other)
    return result


def inference_supported(row, by_id, links, evidence, at, plan):
    if not row["is_inference"]:
        return True
    supports = [
        by_id[l["to_memory_id"]]
        for l in links
        if l["relation"] == "DERIVES"
        and l["from_memory_id"] == row["id"]
        and l["to_memory_id"] in by_id
    ]
    if len(supports) < 2 or any(
        s["truth_state"] != "supported" or s["is_inference"] or s["deleted_at"] for s in supports
    ):
        return False
    if plan.mode in ("current", "general") and any(not current(s, at) for s in supports):
        return False
    return (
        len({s["message_id"] for support in supports for s in evidence.get(support["id"], [])}) >= 2
    )


def search_chunks(database, request, plan, vector, memories, all_rows):
    known_at = timestamp(plan.known_at)
    rows = [
        dict(row)
        for row in database.execute(
            """SELECT c.*,m.source_at FROM chunks c
        JOIN messages m ON m.id=c.message_id WHERE c.user_id=? AND m.user_id=? AND m.role='user'
        AND (? IS NULL OR m.created_at<=?) ORDER BY c.id""",
            (request.user_id, request.user_id, known_at, known_at),
        )
    ]
    by_id = {row["id"]: row for row in rows}
    scores, methods = reciprocal_rank_fusion(
        {
            "vector": vector_candidates(rows, vector),
            "keyword": keyword_candidates(database, request.user_id, request.query, "chunks"),
        }
    )
    selected_ids = {m["id"] for m in memories}
    result = []
    for chunk_id in sorted(scores, key=lambda i: (-scores[i], i)):
        if chunk_id not in by_id:
            continue
        row = by_id[chunk_id]
        sources = [
            dict(s)
            for s in database.execute(
                """SELECT s.memory_id,s.evidence FROM memory_sources s
            JOIN memories m ON m.id=s.memory_id WHERE m.user_id=? AND s.message_id=?
            AND (? IS NULL OR s.recorded_at<=?)""",
                (request.user_id, row["message_id"], known_at, known_at),
            )
        ]
        claims = [all_rows[s["memory_id"]] for s in sources if s["memory_id"] in all_rows]
        invalid = any(
            m["deleted_at"] or m["merged_into_id"] or m["truth_state"] == "retracted"
            for m in claims
        )
        outdated = any(not current(m, now()) for m in claims)
        is_historical = any(historical(m, now()) for m in claims)
        if invalid:
            continue
        if outdated and plan.mode in ("current", "general"):
            continue
        if plan.time_from or plan.time_to:
            original_time = row["source_at"]
            if original_time and (
                (plan.time_from and original_time < timestamp(plan.time_from))
                or (plan.time_to and original_time >= timestamp(plan.time_to))
            ):
                continue
        ranges = []
        for source in sources:
            if source["memory_id"] not in selected_ids:
                continue
            offset = row["text"].find(source["evidence"])
            if offset >= 0:
                ranges.append((offset, offset + len(source["evidence"])))
        mask = list(row["text"])
        for start, end in ranges:
            mask[start:end] = " " * (end - start)
        residual = "".join(mask).strip(" \n\t.!?,;:")
        if ranges and not residual:
            continue
        result.append(
            {key: row[key] for key in ("id", "message_id", "text", "created_at", "source_at")}
            | {
                "score": round(scores[chunk_id], 6),
                "methods": methods[chunk_id],
                "current_state_verified": False,
                "historical": is_historical,
                "disputed": any(m["truth_state"] == "disputed" for m in claims),
                "text": residual if ranges else row["text"],
            }
        )
        if len(result) >= min(3, request.top_k):
            break
    return result


def search_memories(request):
    database = get_connection()
    try:
        plan = plan_query(request, database)
        vector = embeddings.embed_texts([request.query])[0]
        database.execute("BEGIN")
        known_at = timestamp(plan.known_at)
        at = known_at or now()
        rows = load_memories(database, request.user_id, known_at)
        by_id = {row["id"]: row for row in rows}
        links = graph_links(database, request.user_id, known_at)
        active_links = [
            l for l in links if not l["resolved_at"] or known_at and l["resolved_at"] > known_at
        ]
        evidence = {
            row["id"]: evidence_for(database, request.user_id, row["id"], known_at) for row in rows
        }
        chain = reference_chain(rows, links, plan)
        eligible = {}
        certainty = {}
        for row in rows:
            if row["deleted_at"] or row["merged_into_id"]:
                continue
            if row["truth_state"] == "retracted" and not (
                request.include_retracted and plan.mode == "audit"
            ):
                continue
            if row["truth_state"] == "disputed" and not plan.include_uncertainty:
                continue
            if (
                plan.subject
                and row["subject"] != "unknown"
                and row["subject"].casefold() != plan.subject.casefold()
            ):
                continue
            if chain is not None and row["id"] not in chain:
                continue
            matches, certain = temporal_match(row, plan, at)
            if not matches or not inference_supported(row, by_id, active_links, evidence, at, plan):
                continue
            eligible[row["id"]] = row
            certainty[row["id"]] = certain
        vector_ids = vector_candidates(list(eligible.values()), vector)
        keyword_ids = [
            i
            for i in keyword_candidates(
                database, request.user_id, " ".join([request.query, *plan.terms])
            )
            if i in eligible
        ]
        entity_ids = entity_candidates(list(eligible.values()), plan)
        seed_ids = list(dict.fromkeys(vector_ids[:20] + keyword_ids[:20] + entity_ids[:20]))
        graph_ids = expand_graph(seed_ids, active_links, set(eligible))
        scores, methods = reciprocal_rank_fusion(
            {"vector": vector_ids, "keyword": keyword_ids, "entity": entity_ids, "graph": graph_ids}
        )
        ordered = sorted(
            scores,
            key=lambda i: (
                not certainty[i],
                eligible[i]["truth_state"] != "supported",
                bool(eligible[i]["is_inference"]),
                -scores[i],
                i,
            ),
        )
        memories = []
        conflicts = []
        audit = []
        for memory_id in ordered[: request.top_k]:
            row = eligible[memory_id]
            item = public_memory(row) | {
                "score": round(scores[memory_id], 6),
                "methods": methods[memory_id],
                "temporal_certain": certainty[memory_id],
                "evidence": evidence[memory_id],
                "historical": historical(row, at),
                "currently_valid": current(row, at),
                "expired": bool(row["expires_at"] and row["expires_at"] <= at),
                "verified": row["truth_state"] == "supported"
                and not row["is_inference"]
                and certainty[memory_id]
                and bool(evidence[memory_id])
                and (not plan.subject or row["subject"] != "unknown"),
                "relationships": [
                    l
                    for l in links
                    if memory_id in (l["from_memory_id"], l["to_memory_id"])
                    and l["from_memory_id"] in by_id
                    and l["to_memory_id"] in by_id
                ],
            }
            if row["truth_state"] == "disputed":
                conflicts.append(item)
            elif row["truth_state"] == "retracted":
                audit.append(item)
            else:
                memories.append(item)
        chunks = search_chunks(database, request, plan, vector, memories + conflicts, by_id)
        warnings = []
        incomplete_turn_ids = failed_turn_ids(database, request.user_id, known_at)
        if incomplete_turn_ids:
            warnings.append(
                "Memory is incomplete: processing failed for turn(s) "
                + ", ".join(map(str, incomplete_turn_ids))
                + ". Saved current facts may be outdated. Do not assume missing facts were never provided."
            )
        if conflicts:
            warnings.append(
                "Unresolved conflicting claims are disputed; do not assert either as established fact."
            )
        if any(not m["temporal_certain"] for m in memories + conflicts):
            warnings.append(
                "Dates are unknown or incomplete; these facts do not establish coverage of the requested period."
            )
        if any(m["is_inference"] for m in memories):
            warnings.append("Derived facts are uncertain inferences, not explicit user statements.")
        if any(not m["evidence"] for m in memories):
            warnings.append("Some facts lack recoverable source evidence and are unverified.")
        if chain is not None and not memories:
            warnings.append(
                "No supported version-chain evidence establishes the requested relative history."
            )
        if chunks:
            warnings.append(
                "Original excerpts are unverified source text; current structured facts and corrections take precedence."
            )
        if audit:
            warnings.append(
                "Retracted claims are audit records, not evidence of actual past events."
            )
        token = state_token(database, request.user_id)
        database.commit()
        return {
            "state_token": token,
            "plan": plan.model_dump(mode="json"),
            "memories": memories,
            "conflicts": conflicts,
            "audit": audit,
            "chunks": chunks,
            "warnings": warnings,
            "incomplete_turn_ids": incomplete_turn_ids,
        }
    finally:
        database.close()
