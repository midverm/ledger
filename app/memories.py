import json

from app import embeddings, llm
from app.chunks import prepare_chunks, save_chunks
from app.db import (
    change_memory,
    check_memory_state,
    failed_turn_ids,
    get_connection,
    mark_dirty,
    memory_state,
    mutation_lock,
    now,
    record_revision,
    transaction,
    turn_result,
)
from app.models import Comparison, Extraction, Relationship, timestamp
from app.temporal import current


def fact_key(text):
    return " ".join(text.casefold().split()).rstrip(".!?")


def evidence_for(database, user_id, memory_id, known_at=None):
    return [
        dict(row)
        for row in database.execute(
            """
        SELECT s.id,s.message_id,s.chunk_id,s.evidence,s.recorded_at,s.source_at
        FROM memory_sources s JOIN memories m ON m.id=s.memory_id JOIN messages msg ON msg.id=s.message_id
        WHERE m.user_id=? AND msg.user_id=? AND s.memory_id=? AND (? IS NULL OR s.recorded_at<=?)
        ORDER BY s.id""",
            (user_id, user_id, memory_id, known_at, known_at),
        )
    ]


def graph_links(database, user_id, known_at=None):
    return [
        dict(row)
        for row in database.execute(
            """
        SELECT l.* FROM memory_links l JOIN memories a ON a.id=l.from_memory_id
        JOIN memories b ON b.id=l.to_memory_id WHERE a.user_id=? AND b.user_id=?
        AND (? IS NULL OR l.created_at<=?) ORDER BY l.from_memory_id,l.to_memory_id,l.relation""",
            (user_id, user_id, known_at, known_at),
        )
    ]


def public_memory(row):
    return {key: value for key, value in dict(row).items() if key != "embedding"}


def candidate_memories(memory, vector, pool, links):
    """Union multiple signals; never limit matching to five nearest vectors."""
    eligible = [row for row in pool if not row["deleted_at"] and not row["merged_into_id"]]
    structured = [
        row
        for row in eligible
        if row["subject"].casefold() == memory.subject.casefold()
        and row["attribute"].casefold() == memory.attribute.casefold()
    ]
    ranked = [row for row, score in embeddings.rank_rows(eligible, vector, 20) if score >= 0.2]
    import re

    terms = set(re.findall(r"\w+", memory.fact.casefold()))
    lexical = sorted(
        eligible, key=lambda row: -len(terms & set(re.findall(r"\w+", row["fact"].casefold())))
    )[:10]
    selected = {row["id"]: row for row in structured + ranked + lexical}
    roots = {row["root_id"] for row in selected.values() if row["root_id"]}
    connected = set(selected)
    for link in links:
        if link["from_memory_id"] in selected or link["to_memory_id"] in selected:
            connected.update((link["from_memory_id"], link["to_memory_id"]))
    for row in eligible:
        if row["id"] in connected or row["root_id"] in roots:
            selected[row["id"]] = row
    if len(selected) > 100:
        raise ValueError(
            "More than 100 related memories; consolidate or narrow the fact before retrying"
        )
    return list(selected.values())


def _normalize_quote(quote, content):
    if quote in content:
        return quote
    for left, right in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")):
        if len(quote) >= 2 and quote[0] == left and quote[-1] == right:
            inner = quote[1:-1]
            if inner in content:
                return inner
    return quote


def validate_fact(memory, message):
    content = message["content"]
    memory.evidence = _normalize_quote(memory.evidence, content)
    if memory.evidence not in content:
        raise ValueError("Fact evidence must quote the original user message")
    for key in ("valid_from", "valid_to", "event_at", "expires_at"):
        value = getattr(memory, key)
        quote = memory.time_evidence.get(key)
        if quote:
            quote = _normalize_quote(quote, content)
            memory.time_evidence[key] = quote
        if value is not None and (not quote or quote not in content):
            raise ValueError("Every temporal boundary requires an original source quote")
        if quote and value is None:
            raise ValueError("Time evidence must correspond to a supplied boundary")


def _validate_comparison(memory, message, candidates, result):
    by_id = {row["id"]: row for row in candidates}
    ids = [decision.memory_id for decision in result.relationships]
    if len(ids) != len(set(ids)) or set(ids) != set(by_id):
        raise ValueError("Comparison must return exactly one decision per candidate ID")
    versions = []
    canonical_pair = None
    for decision in result.relationships:
        target = by_id[decision.memory_id]
        if decision.relation in ("UPDATES", "CORRECTS"):
            if memory.change_intent == "new":
                raise ValueError("An independent assertion cannot change or retract a prior claim")
            decision.relation = "UPDATES" if memory.change_intent == "transition" else "CORRECTS"
            if not decision.evidence or decision.evidence not in message["content"]:
                raise ValueError("Changes and corrections need an exact original source quote")
            if target["is_inference"]:
                raise ValueError("A derived claim cannot establish a user version chain")
            if target["truth_state"] == "retracted":
                raise ValueError("A retracted claim cannot be updated as historical truth")
            if decision.relation == "UPDATES" and not target["is_latest"]:
                raise ValueError("A transition must extend the latest version")
            if decision.relation == "UPDATES" and not memory.is_current:
                raise ValueError("A historical import cannot supersede current knowledge")
            if decision.relation == "UPDATES" and message["source_at"]:
                target_time = (
                    target["valid_from"] or target.get("source_at") or target["recorded_at"]
                )
                if message["source_at"] < target_time and target["is_current"]:
                    raise ValueError("Older source evidence cannot overwrite newer knowledge")
            transition = timestamp(decision.transition_at)
            if transition and transition not in {
                timestamp(memory.valid_from),
                timestamp(memory.valid_to),
                timestamp(memory.event_at),
            }:
                raise ValueError(
                    "Transition time must be an extracted, evidenced temporal boundary"
                )
            if transition and target["valid_from"] and transition <= target["valid_from"]:
                raise ValueError("A transition cannot end a fact before it started")
            versions.append(decision)
            pair = (target["subject"], target["attribute"])
            if canonical_pair is not None and tuple(
                value.casefold() for value in canonical_pair
            ) != tuple(value.casefold() for value in pair):
                raise ValueError("Versions must describe the same entity and attribute")
            canonical_pair = pair
        elif decision.transition_at is not None:
            raise ValueError("Only transitions may specify transition_at")
        if decision.relation == "DUPLICATE":
            fields = (
                "valid_from",
                "valid_to",
                "event_at",
                "expires_at",
                "is_current",
            )
            incoming = memory.model_dump()
            for field in fields:
                value = (
                    timestamp(incoming[field])
                    if field.endswith("_at") or field in ("valid_from", "valid_to")
                    else incoming[field]
                )
                if value != target[field]:
                    raise ValueError("Duplicates must preserve temporal identity")
            if target["truth_state"] != "supported" or target["is_inference"]:
                raise ValueError("A repeated claim cannot restore invalid or inferred evidence")
            pair = (target["subject"], target["attribute"])
            if canonical_pair is not None and tuple(
                value.casefold() for value in canonical_pair
            ) != tuple(value.casefold() for value in pair):
                raise ValueError("Duplicates must describe the same entity and attribute")
            canonical_pair = pair
    if len(versions) > 1:
        raise ValueError("One new fact cannot have multiple previous versions")
    if any(d.relation == "DUPLICATE" for d in result.relationships) and any(
        d.relation not in ("DUPLICATE", "NEW", "UNRELATED", "EXTENDS") for d in result.relationships
    ):
        raise ValueError("Duplicate decision conflicts with a temporal or truth change")
    if canonical_pair is not None:
        # The stored pair is the canonical name for the slot; the extracted
        # pair is only a proposal, so alignment is applied only once the
        # whole comparison has passed validation.
        memory.subject, memory.attribute = canonical_pair
    return result.relationships


def _can_classify_as_new(memory, candidates, result, vector=None):
    """Allow NEW fallback only for independent assertions that cannot duplicate existing facts."""
    if result is None or memory.change_intent != "new":
        return False
    new_key = fact_key(memory.fact)
    for target in candidates:
        if target["truth_state"] == "retracted" or target["is_inference"]:
            continue
        if fact_key(target["fact"]) == new_key:
            return False
        if vector is not None and target.get("embedding") is not None:
            similarity = float(embeddings.load_vector(target["embedding"]) @ vector)
            if similarity >= 0.75:
                return False
    return True


def compare_fact(memory, message, candidates, vector=None):
    if not candidates:
        return []
    instruction = (
        "Classify EVERY candidate ID exactly once. NEW/UNRELATED: independent information; DUPLICATE: exact "
        "same fact/claim and same real-world period/event (two different values for the same subject and "
        "attribute, such as different employers, are NEW/UNRELATED, never DUPLICATE); UPDATES: evidenced "
        "real-world transition; CORRECTS: explicit correction of an incorrect claim; EXTENDS: compatible "
        "addition; CONTRADICTS: unresolved conflict. Never combine DUPLICATE with UPDATES, CORRECTS, or "
        "CONTRADICTS for the same extraction. "
        "Do not assume one value per attribute: two jobs can coexist. A newly imported old document must "
        "not replace current knowledge. For transitions/corrections cite an exact quote from the new user "
        "message. transition_at must be an explicitly supported real-world time, otherwise null. "
        "Respect the extracted change_intent: a transition preserves earlier truth, while only an "
        "explicit correction retracts it. If change_intent is 'new', never return UPDATES or CORRECTS. "
        "UPDATES and CORRECTS version the target memory's subject and attribute slot. "
        "Event details with a different attribute may EXTEND a state, but do not version that state. "
        "Do not retract an explicit user fact because of an inference. Never confuse recorded_at with valid time."
    )
    data = {
        "new": memory.model_dump(mode="json"),
        "source": message["content"],
        "source_at": message["source_at"],
        "recorded_at": message["created_at"],
        "existing": [public_memory(row) for row in candidates],
    }
    for attempt in range(2):
        result = None
        try:
            result = llm.complete(Comparison, instruction, data)
            return _validate_comparison(memory, message, candidates, result)
        except ValueError as error:
            if attempt:
                if _can_classify_as_new(memory, candidates, result, vector=vector):
                    return [
                        Relationship(memory_id=row["id"], relation="NEW")
                        for row in candidates
                    ]
                raise
            data = data | {
                "validation_error": str(error),
                "previous_comparison": result.model_dump(mode="json") if result else None,
            }
            instruction += (
                " Your previous comparison failed validation. Re-classify EVERY candidate ID and fix "
                "the reported error. Never combine DUPLICATE with UPDATES, CORRECTS, or CONTRADICTS. "
                "Different values for the same attribute (such as another employer) are NEW or UNRELATED, "
                "not DUPLICATE. If change_intent is 'new', never return UPDATES or CORRECTS."
            )


def extract_memories(user_message, assistant_message, pool, recent):
    instruction = (
        "Extract small self-contained facts from the USER message, including explicitly corrected replacements. "
        "Assistant and conversation are reference context, never evidence. Resolve pronouns/entities using "
        'existing subjects and context; use subject "user" for the speaker, normalize attributes consistently. '
        "Set change_intent from the ORIGINAL USER SOURCE: transition for a real-world change where "
        "the earlier state was true, correction only when the user explicitly says a prior claim "
        "was wrong or never true, otherwise new. A new current value is not itself a correction. "
        "For any state transition or correction, extract the resulting state using the matching existing "
        "subject and attribute from entity_attributes rather than inventing a new subject or attribute name. "
        "Avoid extracting both a redundant migration fact and its resulting state; retain a separate "
        "event only when it has independently useful details such as an explicit event date. "
        "Every fact needs a verbatim, contiguous evidence quote copied from user_message (do not wrap it in extra quotation marks). Preserve "
        "original casing, typos and punctuation in evidence, even when normalizing the fact text. "
        "Include valid_from/valid_to/event_at/expires_at only when "
        "supported by explicit date evidence; supply the corresponding exact quote in time_evidence. "
        "Dates may be normalized to calendar boundaries for stated years/ranges; valid_to is exclusive. "
        "Relative dates use source_at when known; do not use receipt time for imported documents. "
        "Unknown dates MUST be null. A present-tense claim alone does not establish its start date. "
        "is_current is false for facts explicitly ended or historical imports. Never fabricate timelines. "
        "Ignore generic questions and greetings. An explicit denial/correction must not become a positive "
        "claim of the denied event. Keep simultaneous facts. Static means durable background; dynamic "
        "means changeable state, including employment, current location and project status."
    )
    data = {
        "user_message": user_message["content"],
        "assistant_reply": assistant_message["content"],
        "recorded_at": user_message["created_at"],
        "source_at": user_message["source_at"],
        "conversation": recent,
        "entities": sorted({row["subject"] for row in pool}),
        "attributes": sorted({row["attribute"] for row in pool}),
        "entity_attributes": sorted(
            {f"{row['subject']}::{row['attribute']}" for row in pool}
        ),
    }
    for attempt in range(2):
        extracted = None
        try:
            extracted = llm.complete(Extraction, instruction, data)
            for memory in extracted.memories:
                validate_fact(memory, user_message)
            return extracted
        except ValueError as error:
            if attempt:
                raise ValueError(
                    f"Fact extraction failed validation after 2 attempts: {error}"
                ) from error
            data = data | {
                "validation_error": str(error),
                "previous_extraction": extracted.model_dump(mode="json") if extracted else None,
            }
            instruction += (
                " Your previous extraction failed validation. Re-extract from the ORIGINAL user message "
                "and fix the reported error. Evidence must be a literal contiguous substring: preserve "
                "its original case, spelling, typos, whitespace and punctuation. Do not paraphrase quotes "
                "or silently omit supported facts to avoid validation. Fact wording may be normalized; "
                "evidence wording may not. All other extraction and temporal rules still apply."
            )


def prepare_memories(user_message, assistant_message):
    database = get_connection()
    try:
        database.execute("BEGIN")
        pool = [
            dict(row)
            for row in database.execute(
                "SELECT * FROM memories WHERE user_id=? ORDER BY id", (user_message["user_id"],)
            )
        ]
        for row in pool:
            row["source_at"] = database.execute(
                "SELECT MAX(source_at) FROM memory_sources WHERE memory_id=?", (row["id"],)
            ).fetchone()[0]
        links = graph_links(database, user_message["user_id"])
        snapshot = memory_state(database, user_message["user_id"])
        recent = [
            dict(row)
            for row in database.execute(
                """SELECT role,content,created_at,source_at FROM messages
            WHERE user_id=? AND session_id=? AND id<? ORDER BY id DESC LIMIT 6""",
                (user_message["user_id"], user_message["session_id"], user_message["id"]),
            )
        ]
        database.commit()
    finally:
        database.close()
    extracted = extract_memories(user_message, assistant_message, pool, recent)
    vectors = embeddings.embed_texts([memory.fact for memory in extracted.memories])
    prepared = []
    for index, (memory, vector) in enumerate(zip(extracted.memories, vectors, strict=True)):
        candidates = candidate_memories(memory, vector, pool, links)
        decisions = compare_fact(memory, user_message, candidates, vector=vector)
        duplicate = next((d.memory_id for d in decisions if d.relation == "DUPLICATE"), None)
        item = {
            "temporary_id": -(index + 1),
            "memory": memory,
            "vector": vector,
            "decisions": decisions,
            "duplicate_id": duplicate,
        }
        prepared.append(item)
        if duplicate is not None:
            continue
        row = memory.model_dump() | {
            "id": item["temporary_id"],
            "user_id": user_message["user_id"],
            "embedding": vector.tobytes(),
            "recorded_at": user_message["created_at"],
            "source_at": user_message["source_at"],
            "root_id": item["temporary_id"],
            "previous_id": None,
            "is_latest": 1,
            "truth_state": "supported",
            "is_inference": 0,
            "deleted_at": None,
            "merged_into_id": None,
            "expired_at": None,
            "revision": 1,
        }
        for field in ("valid_from", "valid_to", "event_at", "expires_at"):
            row[field] = timestamp(getattr(memory, field))
        for decision in decisions:
            target = next(old for old in pool if old["id"] == decision.memory_id)
            apply_decision_state(row, target, decision)
            if decision.relation not in ("NEW", "UNRELATED", "DUPLICATE"):
                links.append(
                    {
                        "from_memory_id": row["id"],
                        "to_memory_id": target["id"],
                        "relation": decision.relation,
                    }
                )
        pool.append(row)
    return prepared, snapshot


def apply_decision_state(new, old, decision):
    if decision.relation in ("UPDATES", "CORRECTS"):
        new["previous_id"] = old["id"]
        new["root_id"] = old["root_id"] or old["id"]
        if decision.relation == "CORRECTS":
            new["is_latest"] = old["is_latest"]
        old["is_latest"] = 0
        old["is_current"] = 0
        if decision.relation == "CORRECTS":
            old["truth_state"] = "retracted"
        else:
            old["valid_to"] = timestamp(decision.transition_at) or old["valid_to"]
    elif decision.relation == "CONTRADICTS":
        if old["is_inference"]:
            old["truth_state"] = "retracted"
            old["is_current"] = 0
        else:
            new["truth_state"] = "disputed"
            old["truth_state"] = "disputed"


def add_source(database, memory_id, message, evidence):
    if evidence not in message["content"]:
        raise ValueError("Source evidence not in original message")
    chunk = database.execute(
        "SELECT id FROM chunks WHERE message_id=? AND user_id=? AND instr(text,?)>0 ORDER BY id LIMIT 1",
        (message["id"], message["user_id"], evidence),
    ).fetchone()
    database.execute(
        """INSERT OR IGNORE INTO memory_sources(memory_id,message_id,chunk_id,evidence,recorded_at,source_at)
        VALUES(?,?,?,?,?,?)""",
        (
            memory_id,
            message["id"],
            chunk[0] if chunk else None,
            evidence,
            now(),
            message["source_at"],
        ),
    )


def invalidate_inferences(database, user_id):
    at = now()
    rows = [
        dict(row) for row in database.execute("SELECT * FROM memories WHERE user_id=?", (user_id,))
    ]
    by_id = {row["id"]: row for row in rows}
    links = graph_links(database, user_id)
    for row in rows:
        if not row["is_inference"] or row["truth_state"] == "retracted":
            continue
        ids = [
            link["to_memory_id"]
            for link in links
            if link["from_memory_id"] == row["id"]
            and link["relation"] == "DERIVES"
            and not link["resolved_at"]
        ]
        supports = [by_id[i] for i in ids]
        source_sets = [{s["message_id"] for s in evidence_for(database, user_id, i)} for i in ids]
        independent = len(set().union(*source_sets)) >= 2 if source_sets else False
        if (
            len(supports) < 2
            or not independent
            or any(s["is_inference"] or not current(s, at) for s in supports)
        ):
            change_memory(database, row["id"], user_id, truth_state="retracted", is_current=0)


def write_memories(database, user_message, prepared):
    if not database.in_transaction:
        raise ValueError("write_memories requires an active transaction")
    user_id = user_message["user_id"]
    id_map = {}
    for item in prepared:
        memory = item["memory"]
        validate_fact(memory, user_message)
        if item["duplicate_id"] is not None:
            memory_id = id_map.get(item["duplicate_id"], item["duplicate_id"])
            target = database.execute(
                "SELECT * FROM memories WHERE id=? AND user_id=?", (memory_id, user_id)
            ).fetchone()
            if target is None or target["truth_state"] != "supported" or target["deleted_at"]:
                raise ValueError("Invalid duplicate target")
        else:
            cursor = database.execute(
                """INSERT INTO memories(user_id,fact,embedding,kind,subject,attribute,recorded_at,
                valid_from,valid_to,event_at,expires_at,is_current,confidence) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    user_id,
                    memory.fact,
                    item["vector"].tobytes(),
                    memory.kind,
                    memory.subject,
                    memory.attribute,
                    now(),
                    timestamp(memory.valid_from),
                    timestamp(memory.valid_to),
                    timestamp(memory.event_at),
                    timestamp(memory.expires_at),
                    memory.is_current,
                    memory.confidence,
                ),
            )
            memory_id = cursor.lastrowid
            database.execute("UPDATE memories SET root_id=? WHERE id=?", (memory_id, memory_id))
            id_map[item["temporary_id"]] = memory_id
            new = dict(
                database.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
            )
            for decision in item["decisions"]:
                target_id = id_map.get(decision.memory_id, decision.memory_id)
                target = database.execute(
                    "SELECT * FROM memories WHERE id=? AND user_id=?", (target_id, user_id)
                ).fetchone()
                if target is None:
                    raise ValueError("Invalid memory target")
                old = dict(target)
                apply_decision_state(new, old, decision)
                changed = {
                    key: old[key]
                    for key in ("is_latest", "is_current", "truth_state", "valid_to")
                    if old[key] != target[key]
                }
                if changed:
                    change_memory(database, target_id, user_id, **changed)
                if decision.relation not in ("NEW", "UNRELATED", "DUPLICATE"):
                    resolved = (
                        now()
                        if decision.relation == "CONTRADICTS" and target["is_inference"]
                        else None
                    )
                    database.execute(
                        "INSERT OR IGNORE INTO memory_links VALUES(?,?,?,?,?)",
                        (memory_id, target_id, decision.relation, now(), resolved),
                    )
                if decision.relation == "CORRECTS":
                    for child in database.execute(
                        """SELECT * FROM memory_links WHERE to_memory_id=?
                        AND relation='UPDATES' AND resolved_at IS NULL""",
                        (target_id,),
                    ).fetchall():
                        database.execute(
                            "INSERT OR IGNORE INTO memory_links VALUES(?,?,?,?,NULL)",
                            (child["from_memory_id"], memory_id, "UPDATES", now()),
                        )
                        database.execute(
                            """UPDATE memory_links SET resolved_at=? WHERE from_memory_id=?
                            AND to_memory_id=? AND relation='UPDATES' """,
                            (now(), child["from_memory_id"], target_id),
                        )
                        change_memory(
                            database, child["from_memory_id"], user_id, previous_id=memory_id
                        )
                    database.execute(
                        """UPDATE memory_links SET resolved_at=? WHERE relation='CONTRADICTS'
                        AND (from_memory_id=? OR to_memory_id=?)""",
                        (now(), target_id, target_id),
                    )
            database.execute(
                "UPDATE memories SET root_id=?,previous_id=?,truth_state=?,is_latest=? WHERE id=?",
                (
                    new["root_id"],
                    new["previous_id"],
                    new["truth_state"],
                    new["is_latest"],
                    memory_id,
                ),
            )
            record_revision(database, memory_id)
            mark_dirty(database, user_id, memory.kind, memory.attribute)
        add_source(database, memory_id, user_message, memory.evidence)
    invalidate_inferences(database, user_id)


def inspect_memories(user_id, include_history=False, include_retracted=False):
    database = get_connection()
    try:
        rows = [
            dict(row)
            for row in database.execute(
                "SELECT * FROM memories WHERE user_id=? AND deleted_at IS NULL ORDER BY id",
                (user_id,),
            )
        ]
        visible = [
            row
            for row in rows
            if (include_history or not row["merged_into_id"])
            and (include_retracted or row["truth_state"] != "retracted")
            and (
                include_history
                or include_retracted
                and row["truth_state"] == "retracted"
                or current({**row, "truth_state": "supported"}, now())
            )
        ]
        ids = {row["id"] for row in visible}
        return {
            "failed_turn_ids": failed_turn_ids(database, user_id),
            "memories": [
                public_memory(row)
                | {
                    "evidence": evidence_for(database, user_id, row["id"]),
                    "revisions": [
                        dict(r) | {"payload": json.loads(r["payload"])}
                        for r in database.execute(
                            "SELECT revision,changed_at,payload FROM memory_revisions WHERE user_id=? AND memory_id=? ORDER BY revision",
                            (user_id, row["id"]),
                        )
                    ],
                }
                for row in visible
            ],
            "links": [
                l
                for l in graph_links(database, user_id)
                if l["from_memory_id"] in ids and l["to_memory_id"] in ids
            ],
        }
    finally:
        database.close()


def delete_memory(memory_id, user_id):
    with transaction() as database:
        row = database.execute(
            "SELECT * FROM memories WHERE id=? AND user_id=?", (memory_id, user_id)
        ).fetchone()
        if row is None:
            raise LookupError("Memory not found")
        if not row["deleted_at"]:
            change_memory(database, memory_id, user_id, deleted_at=now(), is_current=0)
            invalidate_inferences(database, user_id)
    return {"memory_id": memory_id, "deleted": True, "source_content_deleted": False}


def process_turn(turn_id, user_id):
    with mutation_lock:
        with transaction() as database:
            result = turn_result(database, turn_id, user_id)
            messages = [
                dict(row)
                for row in database.execute(
                    "SELECT * FROM messages WHERE turn_id=? AND user_id=?", (turn_id, user_id)
                )
            ]
            if result["status"] == "done":
                return result
            database.execute(
                "UPDATE turns SET status='processing',error=NULL WHERE id=? AND user_id=?",
                (turn_id, user_id),
            )
        try:
            message = next(m for m in messages if m["role"] == "user")
            reply = next(m for m in messages if m["role"] == "assistant")
            chunks = prepare_chunks(message)
            prepared, snapshot = prepare_memories(message, reply)
            with transaction() as database:
                if turn_result(database, turn_id, user_id)["status"] != "done":
                    check_memory_state(database, user_id, snapshot)
                    save_chunks(database, message, chunks)
                    write_memories(database, message, prepared)
                    database.execute(
                        "UPDATE turns SET status='done',error=NULL WHERE id=? AND user_id=?",
                        (turn_id, user_id),
                    )
        except Exception as error:
            with transaction() as database:
                database.execute(
                    "UPDATE turns SET status='failed',error=? WHERE id=? AND user_id=? AND status!='done'",
                    (str(error)[:1000], turn_id, user_id),
                )
        with transaction() as database:
            return turn_result(database, turn_id, user_id)
