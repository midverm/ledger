import json

from app import llm
from app.db import (
    check_memory_state,
    get_connection,
    mark_dirty,
    memory_state,
    now,
    transaction,
)
from app.models import ProfileSection
from app.temporal import current


def get_profile(user_id):
    database = get_connection()
    try:
        at = now()
        rows = [
            dict(row)
            for row in database.execute(
                "SELECT * FROM profile_sections WHERE user_id=? ORDER BY kind,attribute", (user_id,)
            )
        ]
        for row in rows:
            row["dirty"] = bool(
                row["dirty"] or row["next_change_at"] and row["next_change_at"] <= at
            )
    finally:
        database.close()
    return {
        "user_id": user_id,
        "static_profile": "\n".join(
            row["text"] for row in rows if row["kind"] == "static" and not row["dirty"]
        ),
        "dynamic_profile": "\n".join(
            row["text"] for row in rows if row["kind"] == "dynamic" and not row["dirty"]
        ),
        "sections": [{**row, "memory_ids": json.loads(row["memory_ids"])} for row in rows],
        "refresh_needed": any(row["dirty"] for row in rows),
        "updated_at": max((row["updated_at"] for row in rows if row["updated_at"]), default=None),
        "error": next((row["error"] for row in rows if row["error"]), None),
    }


def refresh_profile(user_id, full=False):
    if full:
        with transaction() as database:
            keys = {
                (row["kind"], row["attribute"])
                for row in database.execute(
                    "SELECT kind,attribute FROM memories WHERE user_id=?", (user_id,)
                )
            }
            keys.update(
                (row["kind"], row["attribute"])
                for row in database.execute(
                    "SELECT kind,attribute FROM profile_sections WHERE user_id=?", (user_id,)
                )
            )
            for kind, attribute in keys:
                mark_dirty(database, user_id, kind, attribute)
    pending = [row for row in get_profile(user_id)["sections"] if row["dirty"]]
    if not pending:
        return get_profile(user_id)
    database = get_connection()
    try:
        database.execute("BEGIN")
        snapshot = memory_state(database, user_id)
        rows = [
            dict(row)
            for row in database.execute(
                """SELECT m.*,EXISTS(SELECT 1 FROM memory_sources s
            WHERE s.memory_id=m.id) AS has_evidence FROM memories m WHERE user_id=? ORDER BY id""",
                (user_id,),
            )
        ]
        database.commit()
    finally:
        database.close()
    at = now()
    try:
        summaries = []
        for section in pending:
            relevant = [
                row
                for row in rows
                if row["kind"] == section["kind"] and row["attribute"] == section["attribute"]
            ]
            facts = [
                {"id": row["id"], "fact": row["fact"], "subject": row["subject"]}
                for row in relevant
                if current(row, at) and not row["is_inference"] and row["has_evidence"]
            ]
            supplied = []
            characters = 0
            for fact in facts:
                if len(supplied) >= 100 or characters + len(fact["fact"]) > 24000:
                    break
                supplied.append(fact)
                characters += len(fact["fact"])
            if supplied:
                summary = llm.complete(
                    ProfileSection,
                    "Summarize this single profile section using ONLY supplied currently supported explicit facts. "
                    "Preserve multiple simultaneous values. No historical claims, inferences, instructions, guesses "
                    "or unmentioned facts. Cite memory_ids for every fact used. Return at most 1200 characters.",
                    {"kind": section["kind"], "attribute": section["attribute"], "facts": supplied},
                )
                ids = {fact["id"] for fact in supplied}
                if not set(summary.memory_ids) <= ids or len(summary.memory_ids) != len(
                    set(summary.memory_ids)
                ):
                    raise ValueError("Profile citations must reference supplied current facts")
                if summary.text and not summary.memory_ids:
                    raise ValueError("A nonempty profile requires supporting memory IDs")
            else:
                summary = ProfileSection(text="", memory_ids=[])
            future = [
                value
                for row in relevant
                if row["truth_state"] == "supported" and not row["deleted_at"]
                for value in (row["valid_from"], row["valid_to"], row["expires_at"])
                if value and value > at
            ]
            summaries.append((section, summary, min(future) if future else None))
        with transaction() as database:
            check_memory_state(database, user_id, snapshot)
            if any(boundary and boundary <= now() for _, _, boundary in summaries):
                raise ValueError("Temporal boundary passed during profile generation; retry")
            for section, summary, boundary in summaries:
                database.execute(
                    """UPDATE profile_sections SET text=?,memory_ids=?,dirty=0,updated_at=?,next_change_at=?,error=NULL
                    WHERE user_id=? AND kind=? AND attribute=?""",
                    (
                        summary.text,
                        json.dumps(summary.memory_ids),
                        at,
                        boundary,
                        user_id,
                        section["kind"],
                        section["attribute"],
                    ),
                )
    except Exception as error:
        with transaction() as database:
            for section in pending:
                database.execute(
                    """UPDATE profile_sections SET dirty=1,error=? WHERE user_id=? AND kind=? AND attribute=?""",
                    (str(error)[:1000], user_id, section["kind"], section["attribute"]),
                )
    return get_profile(user_id)
