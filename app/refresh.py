import argparse
import json

from app import embeddings, llm
from app.db import (
    change_memory,
    check_memory_state,
    get_connection,
    mark_dirty,
    memory_state,
    now,
    record_revision,
    transaction,
)
from app.memories import (
    evidence_for,
    fact_key,
    graph_links,
    invalidate_inferences,
    public_memory,
)
from app.models import ConflictReview, Consolidation, timestamp
from app.profile import refresh_profile
from app.temporal import current


def related_batch(rows, after_id=0):
    anchors = sorted(rows, key=lambda row: (row["id"] <= after_id, row["id"]))[:8]
    selected = {row["id"]: row for row in anchors}
    for anchor in anchors:
        for other, score in embeddings.rank_rows(
            rows, embeddings.load_vector(anchor["embedding"]), 8
        ):
            if score < 0.35 and (anchor["subject"], anchor["attribute"]) != (
                other["subject"],
                other["attribute"],
            ):
                continue
            if len(selected) < 16:
                selected[other["id"]] = other
    return list(selected.values()), anchors[-1]["id"] if anchors else after_id


def validate_consolidation(plan, candidates, evidence):
    by_id = {row["id"]: row for row in candidates}
    canonical = {m.canonical_id for m in plan.merges}
    duplicates = [m.duplicate_id for m in plan.merges]
    if len(duplicates) != len(set(duplicates)) or canonical & set(duplicates):
        raise ValueError("Overlapping or circular merges")
    for merge in plan.merges:
        if (
            merge.canonical_id not in by_id
            or merge.duplicate_id not in by_id
            or merge.canonical_id == merge.duplicate_id
        ):
            raise ValueError("Merge targets must be distinct supplied memories")
        a, b = by_id[merge.canonical_id], by_id[merge.duplicate_id]
        fields = (
            "subject",
            "attribute",
            "kind",
            "valid_from",
            "valid_to",
            "event_at",
            "expires_at",
            "is_current",
            "truth_state",
            "previous_id",
        )
        if a["is_inference"] or b["is_inference"] or any(a[key] != b[key] for key in fields):
            raise ValueError("Merges must preserve entity, periods, events and version identity")
        if (a["root_id"] != a["id"] or b["root_id"] != b["id"]) and a["root_id"] != b["root_id"]:
            raise ValueError("Cannot collapse independent version chains")
        if not evidence[a["id"]] or not evidence[b["id"]]:
            raise ValueError("Duplicate merging requires original source evidence")
    remapped = {m.duplicate_id: m.canonical_id for m in plan.merges}
    for derived in plan.derived:
        support = derived.supporting_ids
        if len(set(support)) != len(support) or not set(support) <= by_id.keys():
            raise ValueError("Inferences require distinct supplied support IDs")
        if len({remapped.get(i, i) for i in support}) < 2:
            raise ValueError("Merging cannot reduce inference support to one fact")
        if any(by_id[i]["is_inference"] or not current(by_id[i], now()) for i in support):
            raise ValueError("Inferences require currently supported original facts")
        if len({s["message_id"] for i in support for s in evidence[i]}) < 2:
            raise ValueError("Inferences require independent original source messages")


def copy_sources(database, user_id, origin, target):
    ids = {
        row[0]
        for row in database.execute(
            "SELECT id FROM memories WHERE user_id=? AND id IN (?,?)", (user_id, origin, target)
        )
    }
    if ids != {origin, target}:
        raise ValueError("Invalid source copy targets")
    database.execute(
        """INSERT OR IGNORE INTO memory_sources(memory_id,message_id,chunk_id,evidence,recorded_at,source_at)
        SELECT ?,message_id,chunk_id,evidence,?,source_at FROM memory_sources WHERE memory_id=?""",
        (target, now(), origin),
    )


def merge_memory(database, user_id, canonical_id, duplicate_id):
    copy_sources(database, user_id, duplicate_id, canonical_id)
    for link in graph_links(database, user_id):
        if duplicate_id not in (link["from_memory_id"], link["to_memory_id"]):
            continue
        origin = canonical_id if link["from_memory_id"] == duplicate_id else link["from_memory_id"]
        target = canonical_id if link["to_memory_id"] == duplicate_id else link["to_memory_id"]
        if origin != target:
            database.execute(
                """INSERT OR IGNORE INTO memory_links(from_memory_id,to_memory_id,relation,created_at,resolved_at)
                VALUES(?,?,?,?,?)""",
                (origin, target, link["relation"], now(), link["resolved_at"]),
            )
        database.execute(
            """UPDATE memory_links SET resolved_at=? WHERE from_memory_id=? AND to_memory_id=?
            AND relation=? AND resolved_at IS NULL""",
            (now(), link["from_memory_id"], link["to_memory_id"], link["relation"]),
        )
    for child in database.execute(
        "SELECT id,root_id,previous_id FROM memories WHERE user_id=? AND (root_id=? OR previous_id=?)",
        (user_id, duplicate_id, duplicate_id),
    ).fetchall():
        if child["id"] == duplicate_id:
            continue
        values = {}
        if child["root_id"] == duplicate_id:
            values["root_id"] = canonical_id
        if child["previous_id"] == duplicate_id:
            values["previous_id"] = canonical_id
        change_memory(database, child["id"], user_id, **values)
    change_memory(database, duplicate_id, user_id, merged_into_id=canonical_id, is_current=0)


def save_derived(database, user_id, derived, vector, support_ids):
    at = now()
    rows = [
        dict(row) for row in database.execute("SELECT * FROM memories WHERE user_id=?", (user_id,))
    ]
    if any(
        fact_key(row["fact"]) == fact_key(derived.fact)
        and not row["deleted_at"]
        and row["truth_state"] != "retracted"
        for row in rows
    ):
        return False
    by_id = {row["id"]: row for row in rows}
    supports = [by_id[i] for i in support_ids]
    if any(not current(row, at) or row["is_inference"] for row in supports):
        raise ValueError("Inference support is no longer valid")
    if len({s["message_id"] for i in support_ids for s in evidence_for(database, user_id, i)}) < 2:
        raise ValueError("Inference needs independent original evidence")
    existing = {}
    for link in graph_links(database, user_id):
        if (
            link["relation"] == "DERIVES"
            and not link["resolved_at"]
            and not by_id[link["from_memory_id"]]["merged_into_id"]
        ):
            existing.setdefault(link["from_memory_id"], set()).add(link["to_memory_id"])
    if any(
        ids == set(support_ids) and by_id[i]["truth_state"] == "supported"
        for i, ids in existing.items()
    ):
        return False
    expiries = [s["expires_at"] for s in supports if s["expires_at"]]
    cursor = database.execute(
        """INSERT INTO memories(user_id,fact,embedding,kind,subject,attribute,recorded_at,
        expires_at,is_inference,confidence) VALUES(?,?,?,?,?,?,?,?,1,?)""",
        (
            user_id,
            derived.fact,
            vector.tobytes(),
            derived.kind,
            derived.subject,
            derived.attribute,
            at,
            min(expiries) if expiries else None,
            derived.confidence,
        ),
    )
    memory_id = cursor.lastrowid
    database.execute("UPDATE memories SET root_id=? WHERE id=?", (memory_id, memory_id))
    record_revision(database, memory_id)
    for support_id in support_ids:
        database.execute(
            "INSERT INTO memory_links VALUES(?,?,'DERIVES',?,NULL)", (memory_id, support_id, at)
        )
        copy_sources(database, user_id, support_id, memory_id)
    mark_dirty(database, user_id, derived.kind, derived.attribute)
    return True


def prepare_conflicts(database, user_id):
    rows = {
        row["id"]: dict(row)
        for row in database.execute("SELECT * FROM memories WHERE user_id=?", (user_id,))
    }
    pairs = []
    seen = set()
    for link in graph_links(database, user_id):
        if link["relation"] != "CONTRADICTS" or link["resolved_at"]:
            continue
        ids = tuple(sorted((link["from_memory_id"], link["to_memory_id"])))
        if ids in seen or any(
            rows[i]["truth_state"] != "disputed"
            or rows[i]["deleted_at"]
            or rows[i]["merged_into_id"]
            for i in ids
        ):
            continue
        seen.add(ids)
        pairs.append(
            [public_memory(rows[i]) | {"sources": evidence_for(database, user_id, i)} for i in ids]
        )
        if len(pairs) == 8:
            break
    return pairs


def review_conflicts(pairs):
    resolutions = []
    used = set()
    for facts in pairs:
        result = llm.complete(
            ConflictReview,
            "Recheck original evidence for these disputed claims. UNRESOLVED unless evidence clearly "
            "establishes CORRECTS (earlier claim incorrect), UPDATES (real-world change), or COMPATIBLE "
            "(both may hold). A newer message alone never determines a winner. Cite exact original source "
            "quotes. winner_id is required for CORRECTS/UPDATES, null otherwise. transition_at must be a "
            "boundary already supported by the winning fact, otherwise null. Do not invent dates.",
            {"facts": facts},
        )
        if result.relation == "UNRESOLVED":
            if result.winner_id or result.evidence or result.transition_at:
                raise ValueError("Unresolved conflict cannot claim a resolution")
            continue
        by_id = {row["id"]: row for row in facts}
        if used & by_id.keys():
            raise ValueError("Overlapping conflict resolutions require a fresh snapshot")
        if not result.evidence:
            raise ValueError("Conflict resolution requires original evidence")
        if result.relation == "COMPATIBLE":
            if result.winner_id or result.transition_at:
                raise ValueError("Compatible facts do not have a winner or transition")
            sources = {s["message_id"]: s for row in facts for s in row["sources"]}
        else:
            if result.winner_id not in by_id:
                raise ValueError("Winner must be supplied")
            winner = by_id[result.winner_id]
            if winner["is_inference"]:
                raise ValueError("An inference cannot override an explicit claim")
            sources = {s["message_id"]: s for s in winner["sources"]}
            boundary = timestamp(result.transition_at)
            if boundary and boundary not in {
                winner["valid_from"],
                winner["valid_to"],
                winner["event_at"],
            }:
                raise ValueError("Transition time lacks existing temporal evidence")
        for quote in result.evidence:
            if (
                quote.message_id not in sources
                or quote.quote not in sources[quote.message_id]["evidence"]
            ):
                raise ValueError("Resolution must quote the supplied original evidence")
        if result.relation in ("UPDATES", "CORRECTS"):
            loser = next(row for row in facts if row["id"] != result.winner_id)
            if result.relation == "UPDATES" and not winner["is_current"]:
                raise ValueError("A historical import cannot replace current knowledge")
            loser_source_time = max(
                (s["source_at"] or s["recorded_at"] for s in loser["sources"]),
                default=loser["recorded_at"],
            )
            for quote in result.evidence:
                original_time = sources[quote.message_id]["source_at"]
                if original_time and original_time < loser_source_time:
                    raise ValueError("Older imported evidence cannot overwrite newer knowledge")
        used.update(by_id)
        resolutions.append((facts, result))
    return resolutions


def apply_resolutions(database, user_id, resolutions):
    for facts, result in resolutions:
        ids = [row["id"] for row in facts]
        if result.relation == "COMPATIBLE":
            for memory_id in ids:
                change_memory(database, memory_id, user_id, truth_state="supported")
            relation = "EXTENDS"
            winner, loser = ids
        else:
            winner = result.winner_id
            loser = next(i for i in ids if i != winner)
            a = database.execute(
                "SELECT * FROM memories WHERE id=? AND user_id=?", (winner, user_id)
            ).fetchone()
            b = database.execute(
                "SELECT * FROM memories WHERE id=? AND user_id=?", (loser, user_id)
            ).fetchone()
            if a["previous_id"] or a["root_id"] not in (None, a["id"]) or b["root_id"] == a["id"]:
                raise ValueError("Resolution would overwrite or cycle a version chain")
            change_memory(
                database,
                winner,
                user_id,
                truth_state="supported",
                previous_id=loser,
                root_id=b["root_id"] or loser,
            )
            values = {"is_current": 0, "is_latest": 0}
            if result.relation == "CORRECTS":
                values["truth_state"] = "retracted"
            else:
                values.update(
                    truth_state="supported",
                    valid_to=timestamp(result.transition_at) or b["valid_to"],
                )
            change_memory(database, loser, user_id, **values)
            relation = result.relation
        database.execute(
            """UPDATE memory_links SET resolved_at=? WHERE relation='CONTRADICTS'
            AND ((from_memory_id=? AND to_memory_id=?) OR (from_memory_id=? AND to_memory_id=?))""",
            (now(), winner, loser, loser, winner),
        )
        database.execute(
            "INSERT OR IGNORE INTO memory_links VALUES(?,?,?,?,NULL)",
            (winner, loser, relation, now()),
        )
    for link in graph_links(database, user_id):
        if link["relation"] == "CONTRADICTS" and not link["resolved_at"]:
            endpoints = [
                database.execute(
                    "SELECT * FROM memories WHERE id=? AND user_id=?", (i, user_id)
                ).fetchone()
                for i in (link["from_memory_id"], link["to_memory_id"])
            ]
            if any(
                row["truth_state"] == "retracted" or row["deleted_at"] or row["merged_into_id"]
                for row in endpoints
            ):
                continue
            for memory_id in (link["from_memory_id"], link["to_memory_id"]):
                row = database.execute(
                    "SELECT * FROM memories WHERE id=? AND user_id=?", (memory_id, user_id)
                ).fetchone()
                if (
                    row["truth_state"] == "supported"
                    and not row["deleted_at"]
                    and not row["merged_into_id"]
                ):
                    change_memory(database, memory_id, user_id, truth_state="disputed")


def refresh_user(user_id, full_profile=False):
    result = {
        "user_id": user_id,
        "expired": 0,
        "merged": 0,
        "derived": 0,
        "resolved": 0,
        "error": None,
    }
    with transaction() as database:
        expiring = database.execute(
            """SELECT id FROM memories WHERE user_id=? AND deleted_at IS NULL
            AND expires_at<=? AND expired_at IS NULL""",
            (user_id, now()),
        ).fetchall()
        for row in expiring:
            change_memory(database, row["id"], user_id, expired_at=now())
        result["expired"] = len(expiring)
        invalidate_inferences(database, user_id)
    database = get_connection()
    try:
        database.execute("BEGIN")
        rows = [
            dict(row)
            for row in database.execute(
                "SELECT * FROM memories WHERE user_id=? AND truth_state='supported' AND deleted_at IS NULL AND merged_into_id IS NULL ORDER BY id",
                (user_id,),
            )
        ]
        cursor = database.execute(
            "SELECT memory_id FROM refresh_cursors WHERE user_id=?", (user_id,)
        ).fetchone()
        candidates, next_cursor = related_batch(rows, cursor[0] if cursor else 0)
        evidence = {row["id"]: evidence_for(database, user_id, row["id"]) for row in candidates}
        pairs = prepare_conflicts(database, user_id)
        snapshot = memory_state(database, user_id)
        database.commit()
    finally:
        database.close()
    try:
        if len(candidates) >= 2:
            plan = llm.complete(
                Consolidation,
                "Consolidate only genuine duplicates with identical entity, attribute, period, event and "
                "version identity. Read original sources. Similar text across different periods/events is not "
                "duplicate. Never merge original and inferred facts. Optionally infer cautious useful facts "
                "from at least two current original facts from independent source messages. Mark uncertainty "
                "in wording; no inferred fact overrides an explicit statement. Empty lists are valid.",
                {
                    "facts": [
                        public_memory(row) | {"sources": evidence[row["id"]]} for row in candidates
                    ]
                },
            )
        else:
            plan = Consolidation()
        validate_consolidation(plan, candidates, evidence)
        resolutions = review_conflicts(pairs)
        vectors = embeddings.embed_texts([d.fact for d in plan.derived])
        remapped = {m.duplicate_id: m.canonical_id for m in plan.merges}
        with transaction() as database:
            check_memory_state(database, user_id, snapshot)
            for merge in plan.merges:
                merge_memory(database, user_id, merge.canonical_id, merge.duplicate_id)
            apply_resolutions(database, user_id, resolutions)
            count = 0
            for derived, vector in zip(plan.derived, vectors, strict=True):
                count += save_derived(
                    database,
                    user_id,
                    derived,
                    vector,
                    sorted({remapped.get(i, i) for i in derived.supporting_ids}),
                )
            invalidate_inferences(database, user_id)
            database.execute(
                """INSERT INTO refresh_cursors VALUES(?,?) ON CONFLICT(user_id)
                DO UPDATE SET memory_id=excluded.memory_id""",
                (user_id, next_cursor),
            )
        result.update(merged=len(plan.merges), derived=count, resolved=len(resolutions))
    except Exception as error:
        result["error"] = str(error)[:1000]
    profile = refresh_profile(user_id, full=full_profile)
    result["profile_refresh_needed"] = profile["refresh_needed"]
    result["profile_error"] = profile["error"]
    if not result["error"] and profile["error"]:
        result["error"] = profile["error"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Consolidate one user and refresh affected profile sections"
    )
    parser.add_argument("user_id")
    parser.add_argument("--full-profile", action="store_true")
    args = parser.parse_args()
    if not args.user_id.strip():
        parser.error("user_id must contain text")
    from app.db import init_db

    init_db()
    result = refresh_user(args.user_id, args.full_profile)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["error"] else 0)
