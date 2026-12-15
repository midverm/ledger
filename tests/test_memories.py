import hashlib
import numpy as np
import pytest

from app import embeddings, llm
from app.db import init_db, save_turn
from app.memories import inspect_memories, process_turn
from app.models import Comparison, Extraction, MemoryFact, Relationship, TurnRequest


def _fake_embed_texts(texts):
    if not texts:
        return np.empty((0, embeddings.DIMENSIONS), dtype=np.float32)
    vectors = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.casefold().encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=embeddings.DIMENSIONS).astype(np.float32)
        vec /= np.linalg.norm(vec)
        vectors.append(vec)
    return np.stack(vectors)


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "ledger-test.db"))
    monkeypatch.setattr(embeddings, "embed_texts", _fake_embed_texts)
    init_db()
    return tmp_path / "ledger-test.db"


def _run_turn(user_id, session_id, user_text, assistant_text="Got it."):
    turn = save_turn(
        TurnRequest(
            user_id=user_id,
            session_id=session_id,
            user_message=user_text,
            assistant_message=assistant_text,
        )
    )
    return process_turn(turn["turn_id"], user_id)


def _seed_employer_memories(monkeypatch, user_id="u1"):
    def first_complete(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Acme",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at acme",
                        change_intent="new",
                    ),
                    MemoryFact(
                        fact="User previously worked at Beta",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="previously worked at beta",
                        change_intent="new",
                        is_current=False,
                    ),
                ]
            )
        assert schema is Comparison
        return Comparison(
            relationships=[
                Relationship(memory_id=c["id"], relation="NEW") for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", first_complete)
    res = _run_turn(user_id, "s1", "i work at acme and previously worked at beta")
    assert res["status"] == "done"


def test_google_with_older_employer_recovers_on_retry(temp_db, monkeypatch):
    _seed_employer_memories(monkeypatch)
    comparison_calls = []

    def google_complete(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at google",
                        change_intent="new",
                    )
                ]
            )
        assert schema is Comparison
        comparison_calls.append(data)
        existing = data["existing"]
        if len(comparison_calls) == 1:
            return Comparison(
                relationships=[
                    Relationship(memory_id=existing[0]["id"], relation="DUPLICATE"),
                    Relationship(memory_id=existing[1]["id"], relation="CONTRADICTS"),
                ]
            )
        return Comparison(
            relationships=[Relationship(memory_id=c["id"], relation="NEW") for c in existing]
        )

    monkeypatch.setattr(llm, "complete", google_complete)
    res = _run_turn("u1", "s1", "i work at google")

    assert res["status"] == "done"
    assert res["error"] is None
    assert len(comparison_calls) == 2
    assert "Duplicate decision conflicts with a temporal or truth change" in comparison_calls[1]["validation_error"]
    assert comparison_calls[1]["previous_comparison"] is not None

    state = inspect_memories("u1", include_history=True)
    facts = [m["fact"] for m in state["memories"]]
    assert "User works at Google" in facts
    assert "User works at Acme" in facts
    assert "User previously worked at Beta" in facts


def test_google_with_older_employer_falls_back_to_new_when_retry_still_conflicts(temp_db, monkeypatch):
    _seed_employer_memories(monkeypatch)
    comparison_calls = 0

    def always_conflicting_complete(schema, instruction, data):
        nonlocal comparison_calls
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at google",
                        change_intent="new",
                    )
                ]
            )
        comparison_calls += 1
        existing = data["existing"]
        return Comparison(
            relationships=[
                Relationship(memory_id=existing[0]["id"], relation="DUPLICATE"),
                Relationship(memory_id=existing[1]["id"], relation="CONTRADICTS"),
            ]
        )

    monkeypatch.setattr(llm, "complete", always_conflicting_complete)
    res = _run_turn("u1", "s1", "i work at google")

    assert res["status"] == "done"
    assert comparison_calls == 2
    state = inspect_memories("u1", include_history=True)
    by_fact = {m["fact"]: m for m in state["memories"]}
    assert set(by_fact) == {
        "User works at Acme",
        "User previously worked at Beta",
        "User works at Google",
    }
    assert by_fact["User works at Acme"]["truth_state"] == "supported"
    assert by_fact["User works at Google"]["truth_state"] == "supported"
    assert state["links"] == []


def test_genuine_duplicate_is_still_deduplicated(temp_db, monkeypatch):
    def google_complete(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at google",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[
                Relationship(memory_id=c["id"], relation="DUPLICATE") for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", google_complete)
    first = _run_turn("u1", "s1", "i work at google")
    second = _run_turn("u1", "s1", "i work at google")

    assert first["status"] == "done"
    assert second["status"] == "done"

    state = inspect_memories("u1", include_history=True)
    assert len(state["memories"]) == 1
    assert state["memories"][0]["fact"] == "User works at Google"
    assert len(state["memories"][0]["evidence"]) == 2


def test_conflicting_comparison_does_not_bypass_genuine_duplicate(temp_db, monkeypatch):
    _seed_employer_memories(monkeypatch)

    def add_google(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at google",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[Relationship(memory_id=c["id"], relation="NEW") for c in data["existing"]]
        )

    monkeypatch.setattr(llm, "complete", add_google)
    assert _run_turn("u1", "s1", "i work at google")["status"] == "done"

    def conflicting_duplicate(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at google",
                        change_intent="new",
                    )
                ]
            )
        decisions = []
        for c in data["existing"]:
            if c["fact"] == "User works at Google":
                decisions.append(Relationship(memory_id=c["id"], relation="DUPLICATE"))
            elif c["fact"] == "User works at Acme":
                decisions.append(Relationship(memory_id=c["id"], relation="CONTRADICTS"))
            else:
                decisions.append(Relationship(memory_id=c["id"], relation="UNRELATED"))
        return Comparison(relationships=decisions)

    monkeypatch.setattr(llm, "complete", conflicting_duplicate)
    res = _run_turn("u1", "s1", "i work at google")

    assert res["status"] == "failed"
    assert "Duplicate decision conflicts with a temporal or truth change" in res["error"]
    state = inspect_memories("u1", include_history=True)
    assert len([m for m in state["memories"] if m["fact"] == "User works at Google"]) == 1


def test_updates_and_corrects_safeguards_preserved(temp_db, monkeypatch):
    _seed_employer_memories(monkeypatch)

    # 1. Multiple previous versions must be rejected even with change_intent="transition"
    def multi_update(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="left for google",
                        change_intent="transition",
                    )
                ]
            )
        return Comparison(
            relationships=[
                Relationship(
                    memory_id=c["id"],
                    relation="UPDATES",
                    evidence="left for google",
                )
                for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", multi_update)
    res_multi = _run_turn("u1", "s1", "left for google")
    assert res_multi["status"] == "failed"

    # 2. Missing exact source quote on CORRECTS must be rejected
    def bad_correction_quote(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="actually i work at google",
                        change_intent="correction",
                    )
                ]
            )
        decisions = []
        for c in data["existing"]:
            if c["fact"] == "User works at Acme":
                decisions.append(
                    Relationship(
                        memory_id=c["id"],
                        relation="CORRECTS",
                        evidence="paraphrased quote not in message",
                    )
                )
            else:
                decisions.append(Relationship(memory_id=c["id"], relation="UNRELATED"))
        return Comparison(relationships=decisions)

    monkeypatch.setattr(llm, "complete", bad_correction_quote)
    res_bad_quote = _run_turn("u1", "s1", "actually i work at google")
    assert res_bad_quote["status"] == "failed"
    assert "exact original source quote" in res_bad_quote["error"]

    # 3. Genuine UPDATES on single latest version with exact quote succeeds
    def valid_update(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="left acme for google",
                        change_intent="transition",
                    )
                ]
            )
        decisions = []
        for c in data["existing"]:
            if c["fact"] == "User works at Acme":
                decisions.append(
                    Relationship(
                        memory_id=c["id"],
                        relation="UPDATES",
                        evidence="left acme for google",
                    )
                )
            else:
                decisions.append(Relationship(memory_id=c["id"], relation="UNRELATED"))
        return Comparison(relationships=decisions)

    monkeypatch.setattr(llm, "complete", valid_update)
    res_ok = _run_turn("u1", "s1", "i left acme for google")
    assert res_ok["status"] == "done"

    state = inspect_memories("u1", include_history=True)
    by_fact = {m["fact"]: m for m in state["memories"]}
    assert by_fact["User works at Acme"]["is_current"] == 0
    assert by_fact["User works at Acme"]["is_latest"] == 0
    assert by_fact["User works at Google"]["is_current"] == 1
    assert by_fact["User works at Google"]["previous_id"] == by_fact["User works at Acme"]["id"]


def test_failed_turn_writes_are_transactional(temp_db, monkeypatch):
    _seed_employer_memories(monkeypatch)
    before = inspect_memories("u1", include_history=True)

    def broken_write(database, user_message, prepared):
        database.execute(
            """INSERT INTO memories(user_id,fact,embedding,kind,subject,attribute,recorded_at)
            VALUES(?,?,?,?,?,?,?)""",
            ("u1", "Partial leak", b"\x00" * 1536, "dynamic", "user", "employer", "2026-01-01T00:00:00+00:00"),
        )
        raise RuntimeError("Simulated write failure")

    monkeypatch.setattr("app.memories.write_memories", broken_write)

    def ok_llm(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User works at Google",
                        kind="dynamic",
                        subject="user",
                        attribute="employer",
                        evidence="i work at google",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[Relationship(memory_id=c["id"], relation="NEW") for c in data["existing"]]
        )

    monkeypatch.setattr(llm, "complete", ok_llm)
    res = _run_turn("u1", "s1", "i work at google")

    assert res["status"] == "failed"
    assert "Simulated write failure" in res["error"]
    after = inspect_memories("u1", include_history=True)
    assert [m["fact"] for m in after["memories"]] == [m["fact"] for m in before["memories"]]


def test_evidence_with_extra_outer_quotes_is_normalized(temp_db, monkeypatch):
    def quoted_evidence_complete(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="User's dog is named Tuffy",
                        kind="dynamic",
                        subject="user",
                        attribute="dog_name",
                        evidence="\"actually the dog's name is tuffy\"",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[Relationship(memory_id=c["id"], relation="NEW") for c in data["existing"]]
        )

    monkeypatch.setattr(llm, "complete", quoted_evidence_complete)
    res = _run_turn("u1", "s1", "actually the dog's name is tuffy")

    assert res["status"] == "done"
    state = inspect_memories("u1", include_history=True)
    assert len(state["memories"]) == 1
    assert state["memories"][0]["fact"] == "User's dog is named Tuffy"
    assert state["memories"][0]["evidence"][0]["evidence"] == "actually the dog's name is tuffy"


def test_correction_aligns_subject_attribute_to_existing_version(temp_db, monkeypatch):
    def seed_dog(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="The user has a dog named Chat.",
                        kind="dynamic",
                        subject="user",
                        attribute="pet",
                        evidence="my dog is chat",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[Relationship(memory_id=c["id"], relation="NEW") for c in data["existing"]]
        )

    monkeypatch.setattr(llm, "complete", seed_dog)
    assert _run_turn("u1", "s1", "my dog is chat")["status"] == "done"

    extraction_calls = 0

    def fix_dog_name(schema, instruction, data):
        nonlocal extraction_calls
        if schema is Extraction:
            extraction_calls += 1
            assert "user::pet" in data["entity_attributes"]
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="The user's dog's name is Tuffy.",
                        kind="dynamic",
                        subject="dog",
                        attribute="name",
                        evidence="actually the dog's name is tuffy",
                        change_intent="correction",
                    )
                ]
            )
        return Comparison(
            relationships=[
                Relationship(
                    memory_id=c["id"],
                    relation="CORRECTS",
                    evidence="actually the dog's name is tuffy",
                )
                for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", fix_dog_name)
    res = _run_turn("u1", "s1", "actually the dog's name is tuffy")

    assert res["status"] == "done"
    assert extraction_calls == 1
    state = inspect_memories("u1", include_history=True, include_retracted=True)
    by_fact = {m["fact"]: m for m in state["memories"]}
    assert by_fact["The user has a dog named Chat."]["truth_state"] == "retracted"
    assert by_fact["The user's dog's name is Tuffy."]["truth_state"] == "supported"
    assert by_fact["The user's dog's name is Tuffy."]["previous_id"] == by_fact["The user has a dog named Chat."]["id"]
    assert by_fact["The user's dog's name is Tuffy."]["subject"] == "user"
    assert by_fact["The user's dog's name is Tuffy."]["attribute"] == "pet"


def _seed_dog_named_chat(monkeypatch):
    def seed_dog(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="The user has a dog named Chat.",
                        kind="dynamic",
                        subject="user",
                        attribute="pet",
                        evidence="my dog is chat",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[Relationship(memory_id=c["id"], relation="NEW") for c in data["existing"]]
        )

    monkeypatch.setattr(llm, "complete", seed_dog)
    assert _run_turn("u1", "s1", "my dog is chat")["status"] == "done"


def test_duplicate_with_different_subject_attribute_is_still_deduplicated(temp_db, monkeypatch):
    _seed_dog_named_chat(monkeypatch)

    def duplicate_dog(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="The user has a dog named Chat.",
                        kind="dynamic",
                        subject="dog",
                        attribute="name",
                        evidence="my dog is chat",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[
                Relationship(memory_id=c["id"], relation="DUPLICATE") for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", duplicate_dog)
    res = _run_turn("u1", "s1", "my dog is chat")

    assert res["status"] == "done"
    state = inspect_memories("u1", include_history=True)
    assert len(state["memories"]) == 1
    assert len(state["memories"][0]["evidence"]) == 2


def test_subject_attribute_alignment_does_not_bypass_correction_safeguards(temp_db, monkeypatch):
    _seed_dog_named_chat(monkeypatch)

    # A correction under a different pair still needs an exact source quote.
    def bad_quote_correction(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="The user's dog's name is Tuffy.",
                        kind="dynamic",
                        subject="dog",
                        attribute="name",
                        evidence="actually the dog's name is tuffy",
                        change_intent="correction",
                    )
                ]
            )
        return Comparison(
            relationships=[
                Relationship(
                    memory_id=c["id"],
                    relation="CORRECTS",
                    evidence="paraphrased quote not in message",
                )
                for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", bad_quote_correction)
    res_bad = _run_turn("u1", "s1", "actually the dog's name is tuffy")
    assert res_bad["status"] == "failed"
    assert "exact original source quote" in res_bad["error"]

    # An independent assertion may not retract the prior claim via CORRECTS;
    # it is saved as a separate fact without a version link instead.
    def independent_assertion(schema, instruction, data):
        if schema is Extraction:
            return Extraction(
                memories=[
                    MemoryFact(
                        fact="The user's dog's name is Tuffy.",
                        kind="dynamic",
                        subject="dog",
                        attribute="name",
                        evidence="actually the dog's name is tuffy",
                        change_intent="new",
                    )
                ]
            )
        return Comparison(
            relationships=[
                Relationship(
                    memory_id=c["id"],
                    relation="CORRECTS",
                    evidence="actually the dog's name is tuffy",
                )
                for c in data["existing"]
            ]
        )

    monkeypatch.setattr(llm, "complete", independent_assertion)
    res_new = _run_turn("u1", "s1", "actually the dog's name is tuffy")
    assert res_new["status"] == "done"

    state = inspect_memories("u1", include_history=True, include_retracted=True)
    by_fact = {m["fact"]: m for m in state["memories"]}
    assert by_fact["The user has a dog named Chat."]["truth_state"] == "supported"
    assert by_fact["The user's dog's name is Tuffy."]["truth_state"] == "supported"
    assert by_fact["The user's dog's name is Tuffy."]["previous_id"] is None
    assert state["links"] == []
