from app.models import timestamp


def current(row, at):
    return (
        not row["deleted_at"]
        and not row["merged_into_id"]
        and row["truth_state"] == "supported"
        and row["is_current"]
        and (not row["valid_from"] or row["valid_from"] <= at)
        and (not row["valid_to"] or row["valid_to"] > at)
        and (not row["expires_at"] or row["expires_at"] > at)
    )


def temporal_match(row, plan, at):
    """Return eligibility and whether valid-time coverage is explicitly evidenced."""
    start, end = timestamp(plan.time_from), timestamp(plan.time_to)
    if start or end:
        if row["event_at"]:
            return (
                (not start or row["event_at"] >= start) and (not end or row["event_at"] < end),
                True,
            )
        ends = [value for value in (row["valid_to"], row["expires_at"]) if value]
        effective_end = min(ends) if ends else None
        overlaps = (not end or not row["valid_from"] or row["valid_from"] < end) and (
            not start or not effective_end or effective_end > start
        )
        if not overlaps:
            return False, True
        certain = bool(row["valid_from"] and row["valid_to"])
        if start and not end:
            certain = bool(
                row["valid_from"]
                and row["valid_from"] <= start
                and (effective_end and effective_end > start or row["is_current"] and start <= at)
            )
        return True, certain
    if plan.mode == "current":
        return current(row, at) or (
            row["truth_state"] == "disputed"
            and row["is_current"]
            and (not row["valid_from"] or row["valid_from"] <= at)
            and (not row["valid_to"] or row["valid_to"] > at)
            and (not row["expires_at"] or row["expires_at"] > at)
        ), True
    if plan.mode == "general":
        available = not row["expires_at"] or row["expires_at"] > at
        return available and (
            current(row, at)
            or bool(row["event_at"])
            or (row["truth_state"] == "disputed" and row["is_current"])
        ), True
    if plan.mode == "history" and (
        (row["valid_from"] and row["valid_from"] > at) or (row["event_at"] and row["event_at"] > at)
    ):
        return False, True
    return True, True


def historical(row, at):
    if row["truth_state"] == "retracted" or row["deleted_at"] or row["merged_into_id"]:
        return False
    if row["valid_from"] and row["valid_from"] > at:
        return False
    return bool(
        not row["is_current"]
        or row["valid_to"]
        and row["valid_to"] <= at
        or row["event_at"]
        and row["event_at"] <= at
    )
