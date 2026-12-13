import pytest
from sqlalchemy.orm import Session

from caliper import jobs

pytestmark = pytest.mark.db


def test_job_runs_and_records_run_id(session):
    jobs.HANDLERS["test.ok"] = lambda s, payload: f"run_{payload['n']}"
    jid = jobs.enqueue(session, "test.ok", {"n": 1})
    job = jobs.run_one(session, ["test.ok"])
    assert job.id == jid and job.status == "succeeded" and job.run_id == "run_1"


def test_failures_retry_then_fail(session):
    def boom(s, payload):
        raise RuntimeError("nope")

    jobs.HANDLERS["test.boom"] = boom
    jid = jobs.enqueue(session, "test.boom")
    for _ in range(jobs.MAX_ATTEMPTS):
        jobs.run_one(session, ["test.boom"])
    info = jobs.get(session, jid)
    assert (
        info["status"] == "failed"
        and info["attempts"] == jobs.MAX_ATTEMPTS
        and "nope" in info["error"]
    )


def test_two_workers_never_claim_the_same_job(db_engine):
    with Session(db_engine) as setup:
        ids = {jobs.enqueue(setup, "test.claim") for _ in range(2)}
        setup.commit()
    a, b = Session(db_engine), Session(db_engine)
    try:
        ja, jb = jobs.claim(a, ["test.claim"]), jobs.claim(b, ["test.claim"])
        assert ja and jb and ja.id != jb.id and {ja.id, jb.id} == ids
    finally:
        a.rollback()
        b.rollback()
        a.close()
        b.close()
        with Session(db_engine) as c:
            for j in ids:
                c.delete(c.get(jobs.Job, j))
            c.commit()
