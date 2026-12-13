"""The final exam's machinery (bench/final-exam, docs/FINAL-EXAM.md, D600-D619), without
Modal and without exam data: the beacon draw, the tag-anchored seal, the pin's checks,
the journaled runner, the record checks, the bars on synthetic records, the independent
generator and the decision oracle.

Only dev seeds (the index, < 2^31) are built here; no exam world is simulated, and no
beacon is fetched (a fake relay stands in)."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

FE = Path(__file__).resolve().parents[2] / "bench" / "final-exam"


def _load(name: str):
    if str(FE) not in sys.path:
        sys.path.insert(0, str(FE))
    if name in sys.modules and getattr(sys.modules[name], "__file__", "").startswith(str(FE)):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, FE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def exam():
    return _load("exam")


@pytest.fixture(scope="module")
def sc():
    return _load("exam_score")


@pytest.fixture(scope="module")
def ext():
    return _load("extgen")


@pytest.fixture(scope="module")
def ew():
    return _load("exam_worlds")


@pytest.fixture(scope="module")
def xw():
    return _load("exam_world")


@pytest.fixture(scope="module")
def oc():
    return _load("oc")


# --- the beacon and the seeds (D605) ------------------------------------------------------------


def _beacon(r=1000, sig="ab" * 48):
    return {
        "round": r,
        "signature": sig,
        "randomness": hashlib.sha256(bytes.fromhex(sig)).hexdigest(),
    }


def test_the_round_is_the_first_an_hour_after_the_push(exam):
    from datetime import UTC, datetime, timedelta

    pushed = datetime.fromtimestamp(exam.DRAND["genesis_time"] + 30_000, UTC)
    r = exam.beacon_round(pushed)
    t = exam.round_time(r)
    assert t >= pushed.timestamp() + 3600 > exam.round_time(r - 1)
    assert exam.beacon_round(pushed + timedelta(seconds=3)) == r + 1


def test_the_beacon_needs_two_agreeing_relays_and_a_valid_randomness(exam):
    good = _beacon()
    b = exam.fetch_beacon(1000, fetch=lambda url: dict(good))
    assert b.round == 1000 and b.randomness == good["randomness"]

    def one_up(url):
        if "api.drand.sh" in url and "api2" not in url:
            return dict(good)
        raise OSError("down")

    with pytest.raises(exam.Refusal, match="fewer than two"):
        exam.fetch_beacon(1000, fetch=one_up)
    other = _beacon(sig="cd" * 48)
    answers = itertools.cycle([good, other])
    with pytest.raises(exam.Refusal, match="disagree"):
        exam.fetch_beacon(1000, fetch=lambda url: dict(next(answers)))
    forged = {**good, "randomness": "00" * 32}
    with pytest.raises(exam.Refusal, match="SHA-256"):
        exam.fetch_beacon(1000, fetch=lambda url: dict(forged))
    with pytest.raises(exam.Refusal):
        exam.fetch_beacon(1001, fetch=lambda url: dict(good))  # another round's answer


_ACTOR = {"login": "owner", "id": 1, "type": "User", "site_admin": False}
_IDS = itertools.count(48605100000)


def _ev(kind, ref, before, after, ts):
    """An event as GitHub's `repos/{repo}/activity` returns it (fields as in the live API,
    actor abbreviated)."""
    i = next(_IDS)
    return {"id": i, "node_id": f"PSH_{i}", "before": before, "after": after, "ref": ref,
            "timestamp": ts, "activity_type": kind, "actor": dict(_ACTOR)}  # fmt: skip


C = "9" * 40  # the commit being timed
Z = "0" * 40


def _log(*more):
    """A real-shaped log: older traffic on other branches, the commit's push to master,
    and a tag deletion (the log records deleting a tag but never pushing one)."""
    return [
        _ev("branch_creation", "refs/heads/master", Z, "1" * 40, "2026-10-12T09:23:46Z"),
        _ev("push", "refs/heads/master", "1" * 40, "2" * 40, "2026-10-12T09:25:54Z"),
        _ev("branch_creation", "refs/heads/feature", Z, "3" * 40, "2026-10-20T01:00:00Z"),
        _ev("push", "refs/heads/master", "2" * 40, C, "2026-10-22T00:00:00Z"),
        _ev("pr_merge", "refs/heads/other", "4" * 40, C, "2026-10-22T00:30:00Z"),
        _ev("branch_deletion", "refs/tags/probe-activity-tag", "7" * 40, Z, "2026-10-22T00:40:00Z"),
        *more,
    ]


def _t(ts):
    from datetime import datetime

    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def test_a_commit_is_timed_from_its_first_push_to_a_branch(exam):
    t, ref = exam.published(C, "the pin commit", events=_log())
    assert t == _t("2026-10-22T00:00:00Z") and ref == "refs/heads/master"
    # the log's order is newest first; the order doesn't matter
    assert exam.published(C, "x", events=list(reversed(_log())))[0] == t
    # a tag ref naming the commit is never a publication: the log doesn't record tag
    # pushes, and the exam doesn't time tags
    tag_only = [_ev("push", "refs/tags/final-exam-pin-2", Z, C, "2026-10-21T00:00:00Z")]
    with pytest.raises(exam.Refusal, match="no push of"):
        exam.published(C, "the pin commit", events=tag_only)
    with pytest.raises(exam.Refusal, match="no push of"):
        exam.published(C, "the pin commit", events=[])
    # a descendant pushed earlier doesn't date the commit; only its own push does
    child = _ev("push", "refs/heads/master", "2" * 40, "8" * 40, "2026-10-21T00:00:00Z")
    assert exam.published(C, "x", events=_log(child))[0] == t


def test_the_published_branch_must_keep_the_commit_until_the_draw(exam):
    until = _t("2026-10-22T02:00:00Z")
    after_draw = _ev("branch_deletion", "refs/heads/master", C, Z, "2026-10-22T03:00:00Z")
    assert exam.published(C, "x", until, _log(after_draw))  # history after the draw is moot
    gone = _ev("branch_deletion", "refs/heads/master", C, Z, "2026-10-22T01:00:00Z")
    with pytest.raises(exam.Refusal, match="branch deletion"):
        exam.published(C, "x", until, _log(gone))
    forced = _ev("force_push", "refs/heads/master", C, "5" * 40, "2026-10-22T01:00:00Z")
    with pytest.raises(exam.Refusal, match="force push"):
        exam.published(C, "x", until, _log(forced))
    # ordinary pushes on top, and deletions of other branches, keep it
    on_top = _ev("push", "refs/heads/master", C, "6" * 40, "2026-10-22T01:00:00Z")
    other = _ev("branch_deletion", "refs/heads/other", C, Z, "2026-10-22T01:10:00Z")
    assert exam.published(C, "x", until, _log(on_top, other))
    # the cutoff can be a function of the publication time (the pin's beacon round)
    with pytest.raises(exam.Refusal, match="branch deletion"):
        exam.published(C, "x", lambda t: until, _log(gone))
    # with no cutoff it's now: any removal so far refuses
    with pytest.raises(exam.Refusal, match="branch deletion"):
        exam.published(C, "x", None, _log(after_draw))


def _reg(n=2):
    return {
        "attempt": n,
        "beacon": {**exam_mod().DRAND, "relays": list(exam_mod().DRAND["relays"])},
    }


def exam_mod():
    return _load("exam")


def _touching(table):
    def touching(sha, path):
        assert path == "bench/final-exam/attempt-2/pin.json"
        return list(table.get(sha, []))

    return touching


def test_the_pin_is_timed_from_its_commit_and_a_rival_pin_refuses(exam):
    reg = _reg()
    a = exam.Attempt(2)
    pin_c = C
    # the pin commit and its descendants carry the pin file; earlier commits don't
    table = {C: [C], "6" * 40: [C]}
    pushed, r = exam.pin_timing(a, pin_c, reg, _log(), _touching(table))
    assert pushed == _t("2026-10-22T00:00:00Z") and r == exam.beacon_round(pushed, reg["beacon"])
    cut = exam.round_time(r, reg["beacon"])
    # a rival pin for the attempt published before the round: the draw could have been
    # chosen among candidates, so it's refused
    rival = _ev("push", "refs/heads/try-again", "2" * 40, "a" * 40, "2026-10-22T00:20:00Z")
    with pytest.raises(exam.Refusal, match="rival pin"):
        exam.pin_timing(a, pin_c, reg, _log(rival), _touching({**table, "a" * 40: ["a" * 40]}))
    # ... even one published before the pin (and then deleted)
    early = _ev("push", "refs/heads/try", "2" * 40, "b" * 40, "2026-10-21T20:00:00Z")
    dropped = _ev("branch_deletion", "refs/heads/try", "b" * 40, Z, "2026-10-21T21:00:00Z")
    with pytest.raises(exam.Refusal, match="rival pin"):
        exam.pin_timing(a, pin_c, reg, _log(early, dropped),
                        _touching({**table, "b" * 40: ["b" * 40]}))  # fmt: skip
    # a later pin after the round is known can't change this draw: it's ignored here
    from datetime import UTC, datetime

    late_ts = datetime.fromtimestamp(cut + 60, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    late = _ev("push", "refs/heads/later", "2" * 40, "c" * 40, late_ts)
    assert exam.pin_timing(a, pin_c, reg, _log(late), _touching({**table, "c" * 40: ["c" * 40]}))

    # GitHub not knowing a pushed commit refuses rather than passes
    def unknown(sha, path):
        raise exam.Refusal(f"can't list the history of {sha[:12]} on GitHub: Not Found")

    with pytest.raises(exam.Refusal, match="Not Found"):
        exam.pin_timing(a, pin_c, reg, _log(), unknown)
    # the pin's branch deleted before its round refuses; after it, not
    gone = _ev("branch_deletion", "refs/heads/master", C, Z, "2026-10-22T00:50:00Z")
    with pytest.raises(exam.Refusal, match="branch deletion"):
        exam.pin_timing(a, pin_c, reg, _log(gone), _touching(table))
    gone_late = _ev("branch_deletion", "refs/heads/master", C, Z, late_ts)
    assert exam.pin_timing(a, pin_c, reg, _log(gone_late), _touching(table))


def test_the_beacon_is_fetched_again_and_must_be_the_stored_one(exam):
    from datetime import datetime

    reg = _reg()
    pushed = "2026-10-22T00:00:00Z"
    r = exam.beacon_round(datetime.fromisoformat(pushed.replace("Z", "+00:00")))
    good = _beacon(r)
    body = {"beacon": {"chain_hash": exam.DRAND["chain_hash"], "round": r,
                       "randomness": good["randomness"], "signature": good["signature"]},
            "binding": {"pin_commit": C, "pin_tag_object": "aaa"}}  # fmt: skip
    ev, t = _log(), _touching({C: [C]})
    assert exam.check_beacon(body, reg, fetch=lambda url: dict(good), events=ev, touching=t) == []
    other = _beacon(r, sig="cd" * 48)
    assert exam.check_beacon(body, reg, fetch=lambda url: dict(other), events=ev, touching=t)
    off = {**body, "beacon": {**body["beacon"], "round": r + 1}}
    assert any("isn't the rule's" in x for x in exam.check_beacon(
        off, reg, fetch=lambda url: dict(_beacon(r + 1)), events=ev, touching=t))  # fmt: skip
    # bound to a commit GitHub never saw pushed to a branch: refused
    lost = {**body, "binding": {"pin_commit": "e" * 40}}
    assert any("no push of" in x for x in exam.check_beacon(
        lost, reg, fetch=lambda url: dict(good), events=ev, touching=t))  # fmt: skip


def test_the_seeds_are_bound_to_both_commits_and_not_to_tag_annotations(exam, ew):
    b = ew.Beacon("c", 5, "aa" * 32, "")
    slot = ew.slots()[0]
    s1 = exam.bound_salt("salt", {"seal_commit": "s1", "pin_commit": "p1"})
    s2 = exam.bound_salt("salt", {"seal_commit": "s1", "pin_commit": "p2"})
    s3 = exam.bound_salt("salt", {"seal_commit": "s2", "pin_commit": "p1"})
    seeds = {ew.seed_for(slot, 0, b, x) for x in (s1, s2, s3)}
    assert len(seeds) == 3
    assert exam.sampler_seed(b, "k", s1) != exam.sampler_seed(b, "k", s2)
    # re-making a tag's annotation (a new tag object on the same commit) can't move a seed
    same = exam.bound_salt("salt", {"seal_commit": "s1", "pin_commit": "p1",
                                    "seal_tag_object": "x", "pin_tag_object": "y"})  # fmt: skip
    assert same == s1


def test_the_sealed_decisions_include_the_attempt_records(exam):
    """D600-D619 and the records of the abandoned attempts, D621 (attempt 1) and D631
    (attempt 2), are hashed into the registration; the dev work between them isn't."""
    text = "\n".join(["## D599. other", "a", "## D600. [final-exam] x", "b",
                      "## D619. [final-exam] y", "c", "## D620. other", "d",
                      "## D621. [final-exam] attempt 1", "e", "## D622. other", "f",
                      "## D630. other", "g", "## D631. [final-exam] attempt 2", "h",
                      "## D632. other", "i"])  # fmt: skip
    sec = exam.decisions_section(text)
    assert "D600." in sec and "D619." in sec and "D621." in sec and "e" in sec.split()
    assert "D631." in sec and "h" in sec.split()
    for other in ("D599.", "D620.", "D622.", "D630.", "D632."):
        assert other not in sec
    real = (FE.parents[1] / "DECISIONS.md").read_text()
    sec = exam.decisions_section(real)
    assert "## D621. [final-exam]" in sec and "## D631. [final-exam]" in sec


def test_the_activity_log_is_read_whole_from_gh(exam, monkeypatch):
    """Every page (`gh api --paginate`), one event per line, unfiltered by ref: the log
    can't be asked for one tag, and the exam needs every branch."""
    seen, events = {}, _log()

    class R:
        returncode = 0
        stderr = ""
        stdout = "\n".join(json.dumps(e) for e in events) + "\n"

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return R()

    monkeypatch.setattr(exam.subprocess, "run", run)
    evs = exam.activity()
    assert evs == events
    assert "--paginate" in seen["cmd"] and not any("ref=" in c for c in seen["cmd"])
    R.returncode, R.stderr = 1, "HTTP 403"
    with pytest.raises(exam.Refusal, match="can't read GitHub's activity log"):
        exam.activity()


def test_a_seal_refuses_without_the_attempt_records(exam, tmp_path, monkeypatch):
    """The registration hashes D600-D619 and the attempt records (D621, D631, D634, D653,
    D654, D661); a DECISIONS.md without one of them can't be sealed (Codex review round 1).
    D653 and D654 are titled `[exam]`, the rest `[final-exam]`: either tag counts."""
    assert exam.ATTEMPT_RECORDS == ("D621", "D631", "D634", "D653", "D654", "D661")
    text = "\n".join([f"## D{n}. [final-exam] d{n}\nx" for n in range(600, 620)]
                     + ["## D621. [final-exam] attempt 1\ny"])  # fmt: skip
    (tmp_path / "DECISIONS.md").write_text(text + "\n")
    monkeypatch.setattr(exam, "ROOT", tmp_path)
    with pytest.raises(exam.Refusal, match="D631"):
        exam.build_registration(4)
    (tmp_path / "DECISIONS.md").write_text(text + "\n## D631. [final-exam] attempt 2\nz\n")
    with pytest.raises(exam.Refusal, match="D634"):
        exam.build_registration(4)
    text += "\n## D631. [final-exam] attempt 2\nz\n## D634. [final-exam] attempt 3\nz\n"
    (tmp_path / "DECISIONS.md").write_text(text + "## D653. [exam] identity\nz\n"
                                           "## D654. [exam] stops\nz\n")  # fmt: skip
    with pytest.raises(exam.Refusal, match="D661"):
        exam.build_registration(5)
    (tmp_path / "DECISIONS.md").write_text(text + "## D653. [exam] identity\nz\n"
                                           "## D654. [other] stops\nz\n## D661. [final-exam] cap\nz\n")  # fmt: skip
    with pytest.raises(exam.Refusal, match="D654"):
        exam.build_registration(5)
    real = (FE.parents[1] / "DECISIONS.md").read_text()
    assert "## D634. [final-exam]" in real and "## D661. [final-exam]" in real


def test_the_registered_salt_is_attempt_fives_and_not_an_oc_input(exam, ew):
    """Attempt 5 draws with caliper-final-exam/v6 (D661; attempt 4 drew on /v5), held in
    exam.py (D621): the salt isn't an input of the OC fingerprint (the OC never draws). A
    draw uses the registered salt, never exam_worlds' default."""
    oc = _load("oc")
    assert exam.SALT == "caliper-final-exam/v6"
    assert "exam.py" not in oc.OC_INPUTS
    assert "SALT" not in (FE / "oc.py").read_text()
    b = ew.Beacon("c", 5, "aa" * 32, "")
    slot = ew.slots()[0]
    assert ew.seed_for(slot, 0, b, exam.SALT) != ew.seed_for(slot, 0, b)


def test_seeds_are_never_dev_seeds_and_follow_the_beacon(ew):
    b1 = ew.Beacon("c", 5, "aa" * 32, "")
    b2 = ew.Beacon("c", 5, "bb" * 32, "")
    slot = ew.slots()[0]
    s = [ew.seed_for(slot, k, b1) for k in range(50)]
    assert all(2**31 <= x < 2**32 for x in s) and len(set(s)) == 50
    assert ew.seed_for(slot, 0, b1) == ew.seed_for(slot, 0, b1) != ew.seed_for(slot, 0, b2)
    assert ew.seed_for(slot, 0, b1, "caliper-final-exam/v3") != ew.seed_for(slot, 0, b1)


def test_the_plan_is_the_registered_size(ew):
    p = ew.planned_counts()
    assert p == {"worlds": 976, "core": 480, "stress": 216, "offsim": 280,
                 "h2h_core": 160, "h2h_offsim": 52, "meridian": 132, "pymc_qs": 160,
                 "trust": 296}  # fmt: skip
    kinds = {(x[0], x[1]) for x in ew.slots()}
    assert ("offsim", "pmx") in kinds and ("offsim", "sgw") in kinds


def test_eligibility_is_mechanical(ew):
    w = ew.ExamWorld("core", "caliper-sim", "dtc", "typical", "sampled", None, 3, seed=1)
    ok = {"n_geos": 4, "n_weeks": 104, "n_channels": 5}
    assert ew.eligible(w, ok)
    assert not ew.eligible(w, {**ok, "n_geos": 1})
    assert not ew.eligible(w, {**ok, "n_geos": 100})  # over the head-to-head size
    w20 = ew.ExamWorld("core", "caliper-sim", "dtc", "typical", "sampled", None, 20, seed=1)
    assert ew.eligible(w20, {**ok, "n_geos": 60})  # 31,200: fine outside the h2h slots
    one = ew.ExamWorld("stress", "caliper-sim", "dtc", "typical", "sampled", "one_region", 0, seed=1)
    assert ew.eligible(one, {**ok, "n_geos": 1}) and not ew.eligible(one, ok)


# --- the closure and the seal (D617), in a throwaway repository ---------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          check=True).stdout  # fmt: skip


@pytest.fixture
def repo(exam, tmp_path, monkeypatch):
    """A tiny repository with a closure (the exam's code and a simulator file), a product
    file, and a lock file, wired into the runner."""
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                 "GIT_COMMITTER_EMAIL": "t@t"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    root = tmp_path / "repo"
    fe = root / "bench" / "final-exam"
    fe.mkdir(parents=True)
    (fe / "exam.py").write_text("evaluator = 1\n")
    (root / "sim").mkdir()
    (root / "sim" / "truth.py").write_text("truth = 1\n")
    (root / "service").mkdir()
    (root / "service" / "product.py").write_text("product = 1\n")
    (root / "Cargo.lock").write_text('[[package]]\nname = "rand"\nversion = "0.8.5"\n')
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    monkeypatch.setattr(exam, "ROOT", root)
    monkeypatch.setattr(exam, "HERE", fe)
    monkeypatch.setattr(exam, "REGISTRATION", fe / "registration.json")
    monkeypatch.setattr(exam, "CLOSURE", ("bench/final-exam/exam.py", "sim"))
    monkeypatch.setattr(exam, "LOCKED_PACKAGES", {"Cargo.lock": ("rand",)})
    monkeypatch.setattr(exam, "SALT", "caliper-final-exam/v2")  # the tiny repo's attempt 1
    monkeypatch.setattr(
        exam,
        "build_registration",
        lambda n: {"attempt": n, "closure_tree": exam.closure_tree("HEAD"),
                   "locked_packages": exam.locked_now()},
    )  # fmt: skip
    return root


def test_a_seal_is_a_tagged_commit_and_verifies(exam, repo):
    exam.seal(1)
    assert exam.tag_commit("final-exam-seal-1") == _git(repo, "rev-parse", "HEAD").strip()
    assert "registration.json" in _git(repo, "show", "--stat", "HEAD")
    assert exam.verify_seal(remote=False)["tag"] == "final-exam-seal-1"
    with pytest.raises(exam.Refusal, match="isn't on origin"):
        exam.verify_seal(remote=True)  # the tag was never pushed


def test_a_changed_evaluator_breaks_the_seal_committed_or_not(exam, repo):
    exam.seal(1)
    (repo / "sim" / "truth.py").write_text("truth = 2\n")
    with pytest.raises(exam.Refusal, match="sim/truth.py"):
        exam.verify_seal(remote=False)
    _git(repo, "commit", "-qam", "change the truth")
    with pytest.raises(exam.Refusal, match="sim/truth.py"):
        exam.verify_seal(remote=False)


def test_a_new_evaluator_file_or_dependency_breaks_the_seal(exam, repo):
    exam.seal(1)
    (repo / "sim" / "new.py").write_text("x = 1\n")
    with pytest.raises(exam.Refusal, match="sim/new.py"):
        exam.verify_seal(remote=False)
    (repo / "sim" / "new.py").unlink()
    (repo / "Cargo.lock").write_text('[[package]]\nname = "rand"\nversion = "0.9.0"\n')
    with pytest.raises(exam.Refusal, match="locked dependency"):
        exam.verify_seal(remote=False)


def test_an_edited_registration_breaks_the_seal(exam, repo):
    exam.seal(1)
    reg = json.loads(exam.REGISTRATION.read_text())
    reg["attempt"] = 1
    reg["closure_tree"] = "0" * 64
    exam.REGISTRATION.write_text(json.dumps(reg))
    with pytest.raises(exam.Refusal, match="registration.json differs"):
        exam.verify_seal(remote=False)


def test_product_changes_are_free_and_listed(exam, repo):
    exam.seal(1)
    (repo / "service" / "product.py").write_text("product = 2\n")
    _git(repo, "commit", "-qam", "improve the product")
    assert exam.verify_seal(remote=False)
    ch = exam.product_changes("final-exam-seal-1", "HEAD")
    assert ch["files"] == ["service/product.py"] and not ch["closure"] and not ch["not_allowed"]
    (repo / "elsewhere.txt").write_text("x")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "outside the allowlist")
    assert exam.product_changes("final-exam-seal-1", "HEAD")["not_allowed"] == ["elsewhere.txt"]


def test_a_seal_cant_be_redone(exam, repo):
    exam.seal(1)
    with pytest.raises(exam.Refusal, match="exists"):
        exam.seal(1)
    # a new attempt needs the next salt (attempt 2: /v3)
    with pytest.raises(exam.Refusal, match="ending /v3"):
        exam.seal(2)


def _pin(exam, repo, extra=None):
    a = exam.Attempt(1)
    _git(repo, "tag", "-a", a.seal_tag, "-m", "seal")
    sha = _git(repo, "rev-parse", "HEAD").strip()
    a.dir.mkdir(parents=True)
    a.pin.write_text(json.dumps({"attempt": 1, "sha": sha, "seal_tag": a.seal_tag,
                                 "seal_tag_object": exam.tag_object(a.seal_tag),
                                 "seal_commit": exam.tag_commit(a.seal_tag)}) + "\n")  # fmt: skip
    if extra:
        (repo / extra).write_text("sneaked in\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "pin")
    _git(repo, "tag", "-a", a.pin_tag, "-m", "pin")
    return a


def test_the_pin_file_must_be_the_pin_tags_and_add_only_itself(exam, repo):
    a = _pin(exam, repo)
    assert exam.check_pin(a) == []
    a.pin.write_text(a.pin.read_text() + " ")
    assert any("isn't the file at the pin tag" in x for x in exam.check_pin(a))


def test_a_replaced_seal_tag_is_refused_even_at_the_same_commit(exam, repo, monkeypatch):
    a = _pin(exam, repo)
    first = exam.tag_object(a.seal_tag)
    seeds_before = exam.bound_salt("s", exam.binding(a))
    # a second annotated seal object on the same commit, made after the pin
    commit = exam.tag_commit(a.seal_tag)
    _git(repo, "tag", "-d", a.seal_tag)
    _git(repo, "tag", "-a", a.seal_tag, "-m", "another annotation", commit)
    second = exam.tag_object(a.seal_tag)
    assert second != first and exam.tag_commit(a.seal_tag) == commit
    assert any("isn't the tag object the pin recorded" in x for x in exam.check_pin(a))
    assert exam.bound_salt("s", exam.binding(a)) == seeds_before  # seeds keep the pinned one
    # the same for the pin tag: a re-made annotation leaves the seeds where they were, but
    # the binding records the tag object, so the manifest drawn before no longer verifies
    bind_before = exam.binding(a)
    pin_commit = exam.tag_commit(a.pin_tag)
    _git(repo, "tag", "-d", a.pin_tag)
    _git(repo, "tag", "-a", a.pin_tag, "-m", "another pin annotation", pin_commit)
    after = exam.binding(a)
    assert after["pin_commit"] == bind_before["pin_commit"] == pin_commit
    assert after["pin_tag_object"] != bind_before["pin_tag_object"]
    assert exam.bound_salt("s", after) == seeds_before


def test_the_seal_commit_must_reach_a_branch_and_stay(exam, repo, monkeypatch):
    exam.seal(1)
    tag = "final-exam-seal-1"
    c = exam.tag_commit(tag)
    monkeypatch.setattr(exam, "remote_tag", lambda t: exam.tag_object(t))
    base = [
        _ev("push", "refs/heads/master", "1" * 40, "2" * 40, "2026-11-01T00:00:00Z"),
        _ev("branch_deletion", "refs/tags/probe", "7" * 40, Z, "2026-11-01T00:05:00Z"),
    ]
    # only the tag on the remote (what attempt 1 hit): the log has no record of it
    with pytest.raises(exam.Refusal, match="no push of the seal commit"):
        exam.verify_seal(remote=True, events=base)
    ok = [*base, _ev("push", "refs/heads/master", "2" * 40, c, "2026-11-01T19:27:44Z")]
    assert exam.verify_seal(remote=True, events=ok)["commit"] == c
    moved = [*ok, _ev("force_push", "refs/heads/master", c, "f" * 40, "2026-11-01T20:00:00Z")]
    with pytest.raises(exam.Refusal, match="force push"):
        exam.verify_seal(remote=True, events=moved)
    # and the tag must be on the remote too, unchanged
    monkeypatch.setattr(exam, "remote_tag", lambda t: "e" * 40)
    with pytest.raises(exam.Refusal, match="differs there"):
        exam.verify_seal(remote=True, events=ok)


def test_a_pin_commit_that_changes_more_is_refused(exam, repo):
    a = _pin(exam, repo, extra="service/product.py")
    assert any("more than pin.json" in x for x in exam.check_pin(a))


def test_image_trees_are_extracted_afresh_from_their_tags(exam, repo):
    a = _pin(exam, repo)
    d, info = exam.build_tree(a, "evaluator")
    assert (d / "bench" / "final-exam" / "exam.py").read_text() == "evaluator = 1\n"
    assert info["tag"] == a.seal_tag and info["commit"] == exam.tag_commit(a.seal_tag)
    assert json.loads((d / "BUILD.json").read_text()) == info
    (d / "bench" / "final-exam" / "exam.py").write_text("evaluator = 2\n")
    d2, info2 = exam.build_tree(a, "evaluator")
    assert (d2 / "bench" / "final-exam" / "exam.py").read_text() == "evaluator = 1\n"
    assert info2 == info
    _, prod = exam.build_tree(a, "product")
    assert prod["tag"] == a.pin_tag and prod["tree"] != info["tree"]
    assert exam.check_image(info, info) is None and exam.check_image(prod, info)


def test_locked_versions_are_read_per_package(exam):
    text = '[[package]]\nname = "rand"\nversion = "0.8.5"\n\n[[package]]\nname = "rand"\nversion = "0.9.1"\n\n[[package]]\nname = "serde"\nversion = "1"\n'  # noqa: E501
    assert exam.locked_versions(text, ("rand",), "Cargo.lock") == {"rand": ["0.8.5", "0.9.1"]}


# --- the pin (D601) ----------------------------------------------------------------------------


def _cal_fit() -> dict:
    """A fit inside the product's interval calibration, whatever it is when the test runs
    (the closure's tests are frozen at the seal, the calibration isn't: Codex round 2)."""
    from caliper import interval_calibration as ic

    c = ic.CALIBRATED_CONFIG
    return {"geo_scale": c["geo_scale"], "promo_control": True, "sampler": dict(c["sampler"]),
            "max_lag_weeks": c["max_lag"], "knot_spacing_weeks": c["knot_spacing_weeks"]}  # fmt: skip


def _skill_text(sampler: dict) -> str:
    return '"sampler": ' + json.dumps({**sampler, "seed": 1}) + "\n"


def _other_sampler(sampler: dict) -> dict:
    """A sampler that isn't the calibrated one."""
    return {**sampler, "warmup": sampler["warmup"] + 2000, "draws": sampler["draws"] + 6000}


def _shipped(**over):
    from caliper.trust.report import Options as T
    from caliper.voi.service import Options as R

    s = {
        "fit": _cal_fit(),
        "replan": R(gate=0.9).to_params(),
        "trust": T().to_params(),
        "evidence": {**{p: {"decision": "D999", "file": f"ev_{p}.json", "sha256": ""}
                        for p in ("fit", "replan", "trust")},
                     "cost": {"file": "ev_cost.json", "sha256": ""}},
    }  # fmt: skip
    s.update(over)
    return s


@pytest.fixture
def evidence(exam, tmp_path, monkeypatch):
    """Dev results files bound to the shipped configuration (D601): its config whole, the
    dev seeds and a measured result for each, for the fit its sampler, the exam's
    estimand and the interval table; and the configuration's own cost measurement."""
    s = _shipped()
    hashes = {}
    table_text = json.dumps({"estimand": exam.CALIBRATION_ESTIMAND})
    for part in ("fit", "replan", "trust"):
        rows = [{"seed": x, "metrics": _in_range(exam.EVIDENCE_METRICS[part])}
                for x in (1, 2, 3)]  # fmt: skip
        body = {"config": s[part], "seeds": [1, 2, 3], "results": rows,
                "results_sha256": exam.digest(rows), "commit": "c0ffee",
                "measure": {"script": f"bench/measure_{part}.py", "args": ["--seeds", "1,2,3"]}}  # fmt: skip
        if part == "fit":
            body.update(sampler=s["fit"]["sampler"], estimand=exam.CALIBRATION_ESTIMAND,
                        table_sha256=hashlib.sha256(table_text.encode()).hexdigest())  # fmt: skip
        text = json.dumps(body)
        (tmp_path / f"ev_{part}.json").write_text(text)
        hashes[part] = hashlib.sha256(text.encode()).hexdigest()
    cost = {"config": {k: s[k] for k in ("fit", "replan", "trust")},
            "units": {"fit": {"batches": ["dev_fit_b"]},
                      "trust": {"batches": ["dev_trust_b"]}}}  # fmt: skip
    text = json.dumps(cost)
    (tmp_path / "ev_cost.json").write_text(text)
    hashes["cost"] = hashlib.sha256(text.encode()).hexdigest()
    (tmp_path / "DECISIONS.md").write_text("## D999 the shipped config\n")
    skill = tmp_path / exam.SKILL_REL
    skill.parent.mkdir(parents=True)
    skill.write_text(_skill_text(s["fit"]["sampler"]))
    table = tmp_path / exam.TABLE_REL
    table.parent.mkdir(parents=True)
    table.write_text(table_text)
    monkeypatch.setattr(exam, "ROOT", tmp_path)
    # the product code hasn't changed since commit c0ffee (tmp_path isn't a repository)
    changed: dict[str, list[str]] = {}
    monkeypatch.setattr(exam, "product_code_changes",
                        lambda since, until="HEAD", exclude=(): changed.get(since, [])
                        if since == "c0ffee" else [f"{since!r} isn't a commit"])  # fmt: skip
    hashes["_changed"] = changed
    # the measurement scripts were committed at c0ffee and haven't changed since
    moved: set[str] = set()
    monkeypatch.setattr(exam, "script_changes",
                        lambda commit, script: commit != "c0ffee" or script in moved)  # fmt: skip
    hashes["_moved"] = moved
    return hashes


def _in_range(ranges):
    """A value inside each metric's registered range."""
    return {k: (lo + hi) / 2 if math.isfinite(hi) else lo + 1.0 for k, (lo, hi) in ranges.items()}


def _bind(s, evidence):
    for part, e in s["evidence"].items():
        e["sha256"] = evidence[part]
    return s


def _cost_batch(exam, s, batch_id, unit, **over):
    """A ledgered cost batch: 40 successful calls, 8 in each shape class the exam runs for
    `unit`, 10 container seconds each, $0.50 billed."""
    classes = {c: {"n_ok": 8, "secs_ok": 80.0} for c in exam.exam_class_counts(unit)}
    n = sum(v["n_ok"] for v in classes.values())
    b = {"batch_id": batch_id, "stage": unit, "ended": "2026-11-01T00:00:00+00:00",
         "n_done": n, "n_ok": n, "outcomes": {"ok": n}, "classes": classes,
         "container_seconds": 10.0 * n, "measured_usd": 0.4, "actual_usd": 0.5,
         "billing_final": True, "config_sha256": exam.config_digest(s),
         "product_sha": "c0ffee", "product_clean": True}  # fmt: skip
    b.update(over)
    return b


def test_the_pin_must_match_the_skill_and_the_tables_estimand(exam, evidence):
    s = _bind(_shipped(), evidence)
    assert exam.check_shipped(s) == []
    skill = exam.ROOT / exam.SKILL_REL
    skill.write_text(_skill_text(_other_sampler(s["fit"]["sampler"])))
    assert any("first-fit skill" in x for x in exam.check_shipped(s))
    skill.write_text(_skill_text(s["fit"]["sampler"]))
    (exam.ROOT / exam.TABLE_REL).write_text(json.dumps({"version": "cover-3.1"}))
    assert any("estimand" in x for x in exam.check_shipped(s))
    assert any("table_sha256" in x for x in exam.check_shipped(s))


def test_the_pin_reads_the_repos_own_skill_and_table(exam):
    """What the pin requires of the repo's own files (D601), not what they say today: the
    first-fit skill's sampler must be the shipped (calibrated) one, and the interval table
    must declare the exam's estimand. `check_shipped` on a fit at the calibrated sampler
    refuses for the skill exactly when the skill's sampler differs, and for the table
    exactly when its estimand isn't the exam's; neither side is frozen here. At the
    attempt-3 seal the skill names 4 x 1000/1000 (D630) and the shipped table is
    cover-3.1 with no estimand (D629: cover-4 not adopted), so the repo's table can't be
    pinned yet, for the estimand alone. The test replaces one that asserted the skill
    said 4 x 3000/7000, which D630 legitimately changed (D631)."""
    s = _shipped()  # the fit at the calibrated sampler, whatever it is then
    sk, est = exam.skill_sampler(), exam.table_estimand()
    assert sk is not None, "the pin can't read the skill's example sampler"
    why = exam.check_shipped(s)
    assert any("first-fit skill" in x for x in why) == (sk != s["fit"]["sampler"])
    assert any("interval table's estimand" in x for x in why) == (est != exam.CALIBRATION_ESTIMAND)


def test_a_bound_calibrated_config_pins(exam, evidence):
    s = _bind(_shipped(), evidence)
    assert exam.check_shipped(s) == []


def test_the_pin_refuses_what_the_product_refuses(exam, evidence):
    s = _bind(_shipped(), evidence)
    bad = json.loads(json.dumps(s))
    bad["replan"]["gate"] = 1.01
    assert any("replan" in x for x in exam.check_shipped(bad))
    bad = json.loads(json.dumps(s))
    bad["replan"]["rule"] = "channel:0.9"  # an option this version doesn't have
    assert any("replan" in x for x in exam.check_shipped(bad))
    bad = json.loads(json.dumps(s))
    bad["trust"]["n_origins"] = "two"
    bad["trust"]["bogus"] = 1
    assert any("trust" in x for x in exam.check_shipped(bad))


def test_the_pin_refuses_an_uncalibrated_fit(exam, evidence):
    s = _bind(_shipped(), evidence)
    s["fit"]["sampler"] = _other_sampler(s["fit"]["sampler"])
    assert any("sampler" in x for x in exam.check_shipped(s))
    s = _bind(_shipped(), evidence)
    s["fit"]["max_lag_weeks"] = s["fit"]["max_lag_weeks"] + 5
    assert exam.check_shipped(s)


def test_the_pin_needs_its_evidence(exam, evidence):
    s = _shipped()
    assert any("needs a decision" in x for x in exam.check_shipped(s))
    for e in s["evidence"].values():
        e["sha256"] = "0" * 64
    assert any("not the cited version" in x for x in exam.check_shipped(s))
    _bind(s, evidence)
    s["evidence"]["fit"]["decision"] = "D998"
    assert any("D998" in x for x in exam.check_shipped(s))


def test_the_replan_must_fit_the_simulated_future(exam, evidence):
    s = _bind(_shipped(), evidence)
    s["replan"]["horizon_weeks"] = 52
    assert any("don't fit" in x for x in exam.check_shipped(s))


def test_the_evidence_must_be_for_the_shipped_config_on_dev_seeds(exam, evidence):
    s = _bind(_shipped(), evidence)
    assert exam.check_shipped(s) == []
    p = exam.ROOT / "ev_fit.json"
    body = json.loads(p.read_text())
    for change, why in (
        ({"config": {**body["config"], "max_lag_weeks": 13}}, "isn't the shipped configuration"),
        ({"seeds": []}, "names no training seeds"),
        ({"seeds": [1, 2**31 + 5]}, "isn't a dev seed"),
        ({"estimand": "lifetime"}, "estimand"),
        ({"sampler": {"chains": 2, "warmup": 10, "draws": 10}}, "sampler"),
        ({"results": None}, "no measured results"),
        ({"results": [{"seed": 1, "metrics": {}}]}, "no measured results"),
        # metrics that aren't the registered ones aren't evidence of anything
        (
            {"results": [{"seed": x, "metrics": {"anything": 0}} for x in (1, 2, 3)]},
            "no measured results",
        ),
        (
            {
                "results": [
                    {**r, "metrics": {**r["metrics"], "interval_coverage": float("nan")}}
                    for r in body["results"]
                ]
            },
            "no measured results",
        ),
        (
            {
                "results": [
                    {**r, "metrics": {**r["metrics"], "extra": 1.0}} for r in body["results"]
                ]
            },
            "no measured results",
        ),
        ({"results": body["results"][:1]}, "one measurement for each"),
        ({"results_sha256": "0" * 64}, "results_sha256"),
        (
            {
                "results": [
                    {**r, "metrics": {**r["metrics"], "interval_coverage": 0.99}}
                    for r in body["results"]
                ]
            },
            "results_sha256",
        ),
        ({"commit": None}, "isn't of the product code now"),
        ({"commit": "deadbeef"}, "isn't of the product code now"),
        ({"table_sha256": "0" * 64}, "table_sha256"),
        ({"measure": None}, "no committed measurement command"),
        ({"measure": {"script": "/tmp/m.py", "args": []}}, "isn't a Python file under"),
        ({"measure": {"script": "bench/../x.py", "args": []}}, "isn't a Python file under"),
        ({"measure": {"script": "bench/m.py", "args": [1]}}, "no committed measurement"),
    ):
        text = json.dumps({**body, **change})
        p.write_text(text)
        s["evidence"]["fit"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        assert any(why in x for x in exam.check_shipped(s)), why


@pytest.mark.parametrize(
    ("part", "metric", "value"),
    [("fit", "interval_coverage", 123.0), ("fit", "interval_coverage", -0.1),
     ("fit", "interval_width_rel", 0.5), ("fit", "roi_abs_rel_error", -1.0),
     ("replan", "regret_vs_best", -0.2), ("replan", "regret_vs_hold", 3.0),
     ("replan", "moved_share", 1.5), ("trust", "grade_ab_share", -5.0),
     ("trust", "null_recognised_share", 123.0), ("trust", "interval_coverage", True)],
)  # fmt: skip
def test_evidence_values_outside_their_range_arent_evidence(exam, evidence, part, metric, value):
    # Codex round 5: correctly named metrics with values no measurement could give
    s = _bind(_shipped(), evidence)
    p = exam.ROOT / f"ev_{part}.json"
    body = json.loads(p.read_text())
    rows = [{**r, "metrics": {**r["metrics"], metric: value}} for r in body["results"]]
    text = json.dumps({**body, "results": rows, "results_sha256": exam.digest(rows)})
    p.write_text(text)
    s["evidence"][part]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    assert any(f"evidence: {part}: it has no measured results" in x
               for x in exam.check_shipped(s))  # fmt: skip


def test_the_evidence_must_come_from_its_committed_command(exam, evidence, monkeypatch):
    """The measurement script must be the one committed at the evidence's commit, and
    re-running it (the pin does) must reproduce its results: exactly but for floats, which
    may differ by a relative 1e-9, another machine's last bits (D653)."""
    s = _bind(_shipped(), evidence)
    assert exam.check_shipped(s) == []
    evidence["_moved"].add("bench/measure_trust.py")
    assert any("isn't the one committed" in x for x in exam.check_shipped(s))
    evidence["_moved"].clear()
    p = exam.ROOT / "ev_trust.json"
    body = json.loads(p.read_text())
    ran = []

    def run(script, args, out, rows=body["results"]):
        ran.append((script, args))
        out.write_text(json.dumps({"results": rows}))

    monkeypatch.setattr(exam, "run_measure", run)
    assert exam.reproduce_evidence("trust", p) == []
    assert ran == [("bench/measure_trust.py", ["--seeds", "1,2,3"])]
    other = [{**r, "metrics": {**r["metrics"], "grade_ab_share": 0.1}} for r in body["results"]]
    monkeypatch.setattr(exam, "run_measure",
                        lambda script, args, out: out.write_text(json.dumps({"results": other})))  # fmt: skip
    assert "doesn't reproduce" in " ".join(exam.reproduce_evidence("trust", p))
    # another machine's last bits: accepted (the old raw-float digest refused this)
    drift = [{**r, "metrics": {k: v * (1 + 1e-14) if isinstance(v, float) else v
                               for k, v in r["metrics"].items()}} for r in body["results"]]  # fmt: skip
    assert exam.digest(drift) != body["results_sha256"]
    monkeypatch.setattr(exam, "run_measure",
                        lambda script, args, out: out.write_text(json.dumps({"results": drift})))  # fmt: skip
    assert exam.reproduce_evidence("trust", p) == []
    # a lost row, or a changed seed, is not drift
    for rows in (drift[:-1], [{**r, "seed": r["seed"] + 1} for r in drift]):
        monkeypatch.setattr(exam, "run_measure",
                            lambda script, args, out, rows=rows: out.write_text(
                                json.dumps({"results": rows})))  # fmt: skip
        assert "doesn't reproduce" in " ".join(exam.reproduce_evidence("trust", p))
    # the file must still be the digest of its own results (it wasn't edited)
    edited = {**body, "results": other}
    p.write_text(json.dumps(edited))
    monkeypatch.setattr(exam, "run_measure",
                        lambda script, args, out: out.write_text(json.dumps({"results": other})))  # fmt: skip
    assert "isn't the digest" in " ".join(exam.reproduce_evidence("trust", p))


def test_the_evidence_must_be_of_the_product_code_now(exam, evidence):
    """A measurement at a commit whose product code has since changed isn't evidence."""
    s = _bind(_shipped(), evidence)
    assert exam.check_shipped(s) == []
    evidence["_changed"]["c0ffee"] = ["engine/src/fit.rs"]
    assert any("isn't of the product code now" in x for x in exam.check_shipped(s))


def test_the_pin_needs_a_cost_measurement_of_its_own_configuration(exam, evidence):
    s = _bind(_shipped(), evidence)
    units, why = exam.cost_units(s)
    assert why == []
    # its batches aren't in the ledger yet: the projection leaves the units unmeasured
    led = {"batches": []}
    p = exam.projection(led, shipped=s)
    assert {"fit", "trust", "h2h_caliper"} <= set(p["unmeasured"])
    # in the ledger, ended, of this configuration and product: priced from the ledger
    led = {"batches": [_cost_batch(exam, s, "dev_fit_b", "fit"),
                       _cost_batch(exam, s, "dev_trust_b", "trust")]}  # fmt: skip
    units, why = exam.cost_units(s, led)
    assert why == [], why
    assert units["fit"]["usd"] == pytest.approx(0.5 / 40)
    assert units["fit"]["calls"] == 40 and units["fit"]["batches"] == ["dev_fit_b"]
    assert units["trust"]["calls"] == 40
    p = exam.projection(led, shipped=s)
    assert not {"fit", "trust", "h2h_caliper"} & set(p["unmeasured"])
    p = exam.ROOT / "ev_cost.json"
    body = json.loads(p.read_text())
    for change, want in (
        ({"config": {**body["config"], "fit": {**body["config"]["fit"], "max_lag_weeks": 13}}},
         "isn't the shipped configuration"),
        ({"units": {"fit": body["units"]["fit"]}}, "no measured batches for trust"),
    ):  # fmt: skip
        text = json.dumps({**body, **change})
        p.write_text(text)
        s["evidence"]["cost"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        assert any(want in x for x in exam.check_shipped(s)), want
    s["evidence"].pop("cost")
    assert any("dev cost measurement" in x for x in exam.check_shipped(s))


def test_cost_batches_are_verified_against_the_ledger(exam, evidence):
    """The cost file only names batches: the ledger says what they ran, from which code,
    how many calls they made and what they cost; any batch it can't vouch for leaves the
    unit unmeasured (D616)."""
    s = _bind(_shipped(), evidence)

    def why_with(**over):
        led = {"batches": [_cost_batch(exam, s, "dev_fit_b", "fit", **over),
                           _cost_batch(exam, s, "dev_trust_b", "trust")]}  # fmt: skip
        units, why = exam.cost_units(s, led)
        assert ("fit" not in units) == bool(why)
        return " ".join(why)

    assert why_with() == ""
    assert "hasn't ended" in why_with(ended=None)
    assert "not 'fit'" in why_with(stage="truth")
    assert "another configuration" in why_with(config_sha256=exam.digest({"other": 1}))
    assert "another configuration" in why_with(config_sha256=None)
    assert "uncommitted" in why_with(product_clean=False)
    assert "changed since" in why_with(product_sha="deadbeef")
    assert "changed since" in why_with(product_sha=None)
    assert "needs 30" in why_with(n_ok=12)
    led = {"batches": [_cost_batch(exam, s, "dev_trust_b", "trust")]}
    assert "dev_fit_b isn't in the ledger" in " ".join(exam.cost_units(s, led)[1])
    evidence["_changed"]["c0ffee"] = ["service/src/caliper/trust/report.py"]
    assert "changed since" in why_with()
    evidence["_changed"].clear()
    # a calls count in the file is ignored: the ledger's successful calls count
    p = exam.ROOT / "ev_cost.json"
    body = json.loads(p.read_text())
    body["units"]["fit"]["calls"] = 10_000
    text = json.dumps(body)
    p.write_text(text)
    s["evidence"]["cost"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    led = {"batches": [_cost_batch(exam, s, "dev_fit_b", "fit"),
                       _cost_batch(exam, s, "dev_trust_b", "trust")]}  # fmt: skip
    assert exam.cost_units(s, led)[0]["fit"]["calls"] == 40


def test_an_unsettled_cost_carries_the_margin(exam, evidence):
    s = _bind(_shipped(), evidence)
    final = _cost_batch(exam, s, "dev_fit_b", "fit")
    open_ = _cost_batch(exam, s, "dev_fit_b", "fit", billing_final=False, actual_usd=None)
    tr = _cost_batch(exam, s, "dev_trust_b", "trust")
    u_final = exam.cost_units(s, {"batches": [final, tr]})[0]["fit"]["usd"]
    led = {"batches": [open_, tr]}
    from caliper_sim.lab import budget

    est = budget.batch_cost(open_, budget.overhead(led))
    u_open = exam.cost_units(s, led)[0]["fit"]["usd"]
    assert u_final == pytest.approx(0.5 / 40)
    assert u_open == pytest.approx(est * exam.COST_MARGIN / 40)


def test_cost_is_priced_on_successful_calls_and_the_exams_shape_mix(exam, evidence):
    """Codex round 5: failed calls don't count as measured calls (their bills still do),
    every shape class the exam runs must be measured, and the price is the exam's own mix
    of the classes' mean seconds."""
    s = _bind(_shipped(), evidence)
    tr = _cost_batch(exam, s, "dev_trust_b", "trust")

    def fit(**over):
        return exam.cost_units(s, {"batches": [_cost_batch(exam, s, "dev_fit_b", "fit", **over),
                                               tr]})  # fmt: skip

    # ten more calls that failed: still 40 successes, billed dollars spread over them
    units, why = fit(n_done=50, outcomes={"ok": 40, "error": 10}, container_seconds=500.0)
    assert why == [] and units["fit"]["calls"] == 40
    assert units["fit"]["usd"] == pytest.approx(0.5 / 500 * 10 * 50 / 40)
    # a class the exam runs that the batch didn't measure (or measured too little)
    for gone in ("stress", "offsim", "core:hard"):
        cl = {c: v for c, v in _cost_batch(exam, s, "x", "fit")["classes"].items() if c != gone}
        assert gone in " ".join(fit(classes=cl)[1]), gone
    cl = _cost_batch(exam, s, "x", "fit")["classes"]
    cl["stress"] = {"n_ok": exam.MIN_CLASS_CALLS - 1, "secs_ok": 40.0}
    assert "stress" in " ".join(fit(classes=cl)[1])
    # slow stress worlds raise the price by the exam's share of them
    cl = _cost_batch(exam, s, "x", "fit")["classes"]
    cl["stress"] = {"n_ok": 8, "secs_ok": 8 * 100.0}
    secs = sum(v["secs_ok"] for v in cl.values())
    units, why = fit(classes=cl, container_seconds=secs)
    mix = exam.exam_class_counts("fit")
    mean = sum(k * (100.0 if c == "stress" else 10.0) for c, k in mix.items()) / sum(mix.values())
    assert why == [] and units["fit"]["usd"] == pytest.approx(0.5 / secs * mean)


def test_one_cost_invocation_measures_every_class_of_both_units(exam, evidence, monkeypatch,
                                                                 tmp_path):  # fmt: skip
    """Codex round 6: `dev_smoke.py --cost` once (mocked: no Modal, no images) must call
    the product's fit and trust at least `MIN_CLASS_CALLS` times in every shape class the
    exam prices, and the ledger batches it would write must pass `cost_units`."""
    import types

    ds = _load("dev_smoke")
    s = _bind(_shipped(), evidence)
    calls: dict[str, list[str]] = {}

    def run_batch(name, items, fn, app, tags=None, classes=None, fetch=None):
        if name in ("fit", "trust"):
            assert tags == {"config_sha256": exam.config_digest(s)}
            assert classes is not None and len(classes) == len(items)
            assert callable(fetch)  # the product's records come back by reference (D634)
            calls[name] = list(classes)
        return f"b_{name}", [{"status": "ok"} for _ in items]

    monkeypatch.setattr(ds, "run_batch", run_batch)
    monkeypatch.setattr(ds, "dev_tree", lambda dest, role: dest)
    monkeypatch.setitem(sys.modules, "exam_modal", types.SimpleNamespace(
        app=None, evaluator_stage=None, product_stage=None))  # fmt: skip
    monkeypatch.setattr(exam, "product_job", lambda stage, e, x, sh: json.dumps({"stage": stage}))
    shipped = tmp_path / "shipped.json"
    shipped.write_text(json.dumps(s))
    out = tmp_path / "cost.json"
    ds.main(["--shipped", str(shipped), "--cost", str(out)])
    assert json.loads(out.read_text())["units"] == {"fit": {"batches": ["b_fit"]},
                                                     "trust": {"batches": ["b_trust"]}}  # fmt: skip
    for unit in exam.CONFIG_COST_UNITS:
        got = {c: calls[unit].count(c) for c in exam.exam_class_counts(unit)}
        assert min(got.values()) >= exam.MIN_CLASS_CALLS, (unit, got)
    # the ledger batches such a run writes (every call successful) price both units
    led = {"batches": []}
    for unit, bid in (("fit", "dev_fit_b"), ("trust", "dev_trust_b")):
        cl = {c: {"n_ok": calls[unit].count(c), "secs_ok": 10.0 * calls[unit].count(c)}
              for c in set(calls[unit])}  # fmt: skip
        n = len(calls[unit])
        led["batches"].append(_cost_batch(exam, s, bid, unit, n_done=n, n_ok=n, classes=cl,
                                          container_seconds=10.0 * n))  # fmt: skip
    units, why = exam.cost_units(s, led)
    assert why == [] and set(units) == {"fit", "trust"}, why
    # too few dev worlds is refused before anything runs
    calls.clear()
    with pytest.raises(SystemExit, match="can't cover every class"):
        ds.main(["--shipped", str(shipped), "--cost", str(out), "--n", "30"])
    assert calls == {}


def test_the_shipped_replan_must_ask_the_registered_question(exam, evidence):
    s = _bind(_shipped(), evidence)
    s["replan"]["max_multiplier"] = 2.0
    assert any("registered decision" in x for x in exam.check_shipped(s))
    s = _bind(_shipped(), evidence)
    s["replan"]["cap_monthly"] = 100000.0
    assert any("cap_monthly" in x for x in exam.check_shipped(s))


# --- the journal, the drive and the record checks (D618) -----------------------------------------


@pytest.fixture
def attempt(exam, tmp_path, monkeypatch):
    from caliper_sim.lab import budget

    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    monkeypatch.setattr(exam, "ROOT", tmp_path)
    monkeypatch.setattr(exam, "HERE", tmp_path / "bench" / "final-exam")
    a = exam.Attempt(1)
    a.dir.mkdir(parents=True)
    a.pin.write_text('{"pin": 1}\n')
    del budget
    return a


class _Call:
    def __init__(self, res, cid):
        self.res, self.object_id = res, cid

    def get(self, timeout=None):  # noqa: ARG002
        if isinstance(self.res, BaseException):
            raise self.res
        return self.res


class _Fn:
    """`spawn` answers from a script per key (the first argument)."""

    def __init__(self, script):
        self.script, self.calls, self.n = {k: list(v) for k, v in script.items()}, [], 0

    def spawn(self, key, *args):  # noqa: ARG002
        self.calls.append(key)
        self.n += 1
        return _Call(self.script[key].pop(0), f"fc-{key}-{self.n}")


class _App:
    app_id = "ap-test"


def _done(a, got):
    def done(key, res, status, att):
        rec = {"key": key, "status": status, "attempts": att}
        p = a.dir / "records" / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))
        got[key] = (status, att)
        return rec, p

    return done


def test_the_journal_is_a_chain_bound_to_the_pin(exam, attempt):
    ph = exam.pin_hash(attempt)
    j = exam.Journal(attempt.journal, ph)
    for i in range(3):
        j.append({"event": "x", "i": i})
    js = j.entries()
    assert exam.check_journal(js, ph) == []
    assert exam.check_journal(js, "other")
    js[1]["i"] = 9
    assert any("altered" in x for x in exam.check_journal(js, ph))


def test_every_call_is_journaled_before_dispatch_and_retried_once(exam, attempt):
    ph = exam.pin_hash(attempt)
    fn = _Fn({
        "a": [{"status": "error"}, {"status": "ok", "function_seconds": 1}],
        "b": [TimeoutError("lost"), RuntimeError("container")],
        "c": [{"status": "fit_refused", "function_seconds": 1}],
    })  # fmt: skip
    got = {}
    run = {"hold_batch": "none"}
    exam.drive(attempt, ph, run, "fit", "caliper", _App(), fn, [(k, (k,)) for k in "abc"], 0.01,
               _done(attempt, got))  # fmt: skip
    assert got == {"a": ("ok", 2), "b": ("infra", 2), "c": ("fit_refused", 1)}
    assert sorted(fn.calls) == ["a", "a", "b", "b", "c"]
    js = exam.Journal(attempt.journal, ph).entries()
    assert exam.check_journal(js, ph) == []
    for e in js:
        if e["event"] == "dispatch":
            alloc = [x for x in js if x["event"] == "allocate" and x["key"] == e["key"]
                     and x["attempt"] == e["attempt"]]  # fmt: skip
            assert alloc and alloc[0]["n"] < e["n"] and e["call_id"].startswith("fc-")
    assert sum(e["event"] == "result" and e["final"] for e in js) == 3


def test_resume_collects_dispatched_calls_and_counts_tries(exam, attempt):
    ph = exam.pin_hash(attempt)
    j = exam.Journal(attempt.journal, ph)
    # d: dispatched, never collected; e: two tries already used
    j.append({"event": "allocate", "stage": "fit", "key": "d", "attempt": 1})
    j.append({"event": "dispatch", "stage": "fit", "key": "d", "attempt": 1, "call_id": "fc-old"})
    for att in (1, 2):
        j.append({"event": "allocate", "stage": "fit", "key": "e", "attempt": att})
        j.append({"event": "dispatch", "stage": "fit", "key": "e", "attempt": att, "call_id": "x"})
        j.append({"event": "result", "stage": "fit", "key": "e", "attempt": att,
                  "status": "timeout", "final": False, "digest": None, "path": None})  # fmt: skip
    fn = _Fn({})
    collected = []

    def from_id(cid):
        collected.append(cid)
        return _Call({"status": "ok", "function_seconds": 1}, cid)

    got = {}
    exam.drive(attempt, ph, {"hold_batch": "none"}, "fit", "caliper", _App(), fn,
               [("d", ("d",)), ("e", ("e",))], 0.01, _done(attempt, got), from_id=from_id)  # fmt: skip
    assert fn.calls == [] and collected == ["fc-old"]
    assert got == {"d": ("ok", 1), "e": ("timeout", 2)}


def test_records_and_the_journal_must_match_both_ways(exam, attempt):
    ph = exam.pin_hash(attempt)
    body = {"worlds": [{"key": "w1"}, {"key": "w2"}]}
    j = exam.Journal(attempt.journal, ph)
    rec = {"key": "w1", "stage": "fit", "status": "ok", "pin_hash": ph}
    p = exam.record_path(attempt, "fit", "w1")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(rec))
    j.append({"event": "result", "stage": "fit", "key": "w1", "attempt": 1, "status": "ok",
              "final": True, "digest": exam.digest(rec), "path": str(p.relative_to(exam.ROOT))})  # fmt: skip
    head = j.append({"event": "lock"})
    lock = {"pin_hash": ph, "journal_entries": head["n"] + 1, "journal_head": head["hash"]}
    js = j.entries()
    assert exam.check_records(attempt, body, js, lock, ph) == []
    # an unjournaled record
    q = exam.record_path(attempt, "fit", "w2")
    q.write_text(json.dumps({"key": "w2", "stage": "fit", "status": "ok", "pin_hash": ph}))
    assert any("never recorded" in x for x in exam.check_records(attempt, body, js, lock, ph))
    q.unlink()
    # an edited record
    p.write_text(json.dumps({**rec, "status": "error"}))
    assert any("not the journal's" in x for x in exam.check_records(attempt, body, js, lock, ph))
    # a journaled record that is gone
    p.unlink()
    assert any("missing" in x for x in exam.check_records(attempt, body, js, lock, ph))
    # a lock that doesn't match the journal's end
    p.write_text(json.dumps(rec))
    bad = {**lock, "journal_entries": 1}
    assert any("LOCK" in x for x in exam.check_records(attempt, body, js, bad, ph))


def test_work_artifacts_are_authenticated(exam, attempt):
    ph = exam.pin_hash(attempt)
    j = exam.Journal(attempt.journal, ph)
    p = exam.work_path(attempt, "w1", "meridian")
    p.parent.mkdir(parents=True)
    rec = {"status": "ok", "roi_mean": {"a": 1.0}}
    p.write_text(json.dumps(rec))
    j.append({"event": "result", "stage": "h2h_meridian", "key": "w1", "attempt": 1,
              "status": "ok", "final": True, "digest": exam.digest(rec),
              "path": str(p.relative_to(exam.ROOT))})  # fmt: skip
    assert exam.authenticated(attempt, ph, p) == rec
    p.write_text(json.dumps({"status": "ok", "roi_mean": {"a": 2.0}}))
    with pytest.raises(exam.Refusal):
        exam.authenticated(attempt, ph, p)


def test_run_refuses_without_the_flag(exam):
    with pytest.raises(exam.Refusal, match=exam.FLAG):
        exam.preflight(False, False)


def test_run_refuses_after_the_lock_and_a_second_start(exam, attempt, monkeypatch):
    monkeypatch.setattr(exam, "verify_seal", lambda remote=True: {})
    monkeypatch.setattr(exam, "attempt", lambda: attempt)
    attempt.lock.write_text("{}")
    with pytest.raises(exam.Refusal, match="LOCK"):
        exam.preflight(True, False)
    attempt.lock.unlink()
    attempt.run.write_text("{}")
    with pytest.raises(exam.Refusal, match="RUN.json"):
        exam.preflight(True, False)


def test_the_claim_is_exclusive_and_holds_the_workload(exam, attempt):
    from caliper_sim.lab import budget

    ph = exam.pin_hash(attempt)
    run = exam.claim(attempt, {"manifest_hash": "m"}, ph, 5.0)
    led = budget.load_ledger()
    hold = [b for b in led["batches"] if b["batch_id"] == run["hold_batch"]]
    assert hold and hold[0]["reserved_usd"] == 5.0
    with pytest.raises(exam.Refusal):
        exam.claim(attempt, {"manifest_hash": "m"}, ph, 5.0)


def test_the_projection_names_its_units_and_refuses_unmeasured_ones(exam, tmp_path, monkeypatch):
    led = {"batches": []}
    p = exam.projection(led)
    assert set(p["unmeasured"]) >= {"export", "fit", "truth", "h2h_prep"}
    n = exam.counts()
    assert n["pymc_qs"] == 160 and n["meridian"] == 132
    assert n["export"] == n["fit"] == n["truth"] == 976


# --- the bars on synthetic records (D608-D615) -----------------------------------------------------

#: A draw of the good product that passes (it passes about 81% of draws: the OC measures
#: that rate; these tests need one passing record to perturb). Round 4's null claims
#: changed the draw sequence and seed 11 now misses T7 by a 3-SD tail (median 10.27,
#: limit 10; mean over draws 8.7, SD 0.5), so the fixture moved to 12.
GOOD_SEED = 12


@pytest.fixture(scope="module")
def good(oc, sc):
    sc.BOOT_N = 300
    es_list = oc.entries()
    rng = np.random.default_rng(GOOD_SEED)
    rec = oc.simulate(es_list, rng, "good", oc.stored_calibrations())
    return es_list, rec


def _score(sc, es_list, rec, **kw):
    return sc.score(es_list, rec["fits"], rec["trusts"], rec["truths"], rec["h2h"], **kw)


def _copy(rec):
    return json.loads(json.dumps(rec))


def test_a_good_product_passes_and_the_first_line_is_the_scope(sc, good):
    res = _score(sc, *good)
    assert res["verdict"] == "PASS", (res["failed"], res["incomplete"])
    assert res["statement"].startswith("PASS. Scope:")
    assert set(res["bars"]) == set(sc.BARS) and len(sc.BARS) == 32


def test_a_stopped_run_cant_pass(sc, good):
    assert _score(sc, *good, run_complete=False)["verdict"] == "INCOMPLETE"


def test_caliper_failing_the_head_to_head_is_scored_at_the_cap(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    for h in rec["h2h"]:
        if h["part"] == "core":
            h["engines"]["caliper"] = {"status": "error"}
    res = _score(sc, es_list, rec)
    assert res["bars"]["H1"] is False and res["bars"]["H3"] is False
    assert res["detail"]["H1"]["completeness"]["complete"]


def test_reference_failures_shrink_the_denominator_to_incomplete_not_pass(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    lost = 0
    for h in rec["h2h"]:
        if h["part"] == "offsim" and lost < 12:
            h["engines"]["meridian"] = {"status": "error"}
            lost += 1
    res = _score(sc, es_list, rec)
    assert res["bars"]["H2"] is None and res["verdict"] == "INCOMPLETE"


def test_one_loss_in_a_small_cell_is_tolerated(sc):
    assert sc.cell_minimum(8) == 7 and sc.cell_minimum(1) == 1 and sc.cell_minimum(48) == 44
    c = sc.completeness({"a": 8, "b": 8}, {"a": 7, "b": 8})
    assert c["complete"]
    assert not sc.completeness({"a": 8, "b": 8}, {"a": 6, "b": 8})["complete"]


def test_a_rule_that_never_moves_fails_the_usefulness_bar(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    for t in rec["truths"]:
        if "replan" in t:
            t["replan"]["shipped"] = {"true_profit": 0.0, "regret_pct": 0.0}
    res = _score(sc, es_list, rec)
    assert res["bars"]["R2"] is False and res["bars"]["R1"] is True


def test_a_plan_that_loses_money_in_one_business_model_fails(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    for t in rec["truths"]:
        if "replan" in t and t["business_model"] == "qsr":
            t["replan"]["shipped"]["regret_pct"] += 30.0
    res = _score(sc, es_list, rec)
    assert res["bars"]["R1g"] is False


def test_lockstep_dropping_the_pair_is_the_contract_claiming_it_isnt(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    keys = {e["key"] for e in es_list if e["case"] == "lockstep_exact"}
    for f in rec["fits"]:
        if f["key"] in keys:
            f.update(status="ok", claims=[{"channel": "c2", "median": 1.0}])
    assert _score(sc, es_list, rec)["bars"]["F1"] is True
    for f in rec["fits"]:
        if f["key"] in keys:
            f["claims"].append({"channel": "c0", "median": 1.0})
    assert _score(sc, es_list, rec)["bars"]["F1"] is False


def test_widening_every_interval_fails_sharpness(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    for f in rec["fits"]:
        for c in f.get("claims") or []:
            if c.get("cal_low"):
                c["cal_low"] /= 100
                c["cal_high"] *= 100
    res = _score(sc, es_list, rec)
    assert res["bars"]["U3"] is False and res["bars"]["C1"] is True


def test_reversed_grades_fail(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    flip = {"A": "D", "B": "C", "C": "B", "D": "A"}
    for t in rec["trusts"]:
        for c in t.get("claims") or []:
            if c.get("grade") in flip:
                c["grade"] = flip[c["grade"]]
    res = _score(sc, es_list, rec)
    assert res["bars"]["T1"] is False


def test_inventing_an_effect_for_a_zero_channel_fails(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    nulls = {t["key"]: t["null_channel"] for t in rec["truths"] if t.get("null_channel")}
    for f in rec["fits"]:
        for c in f.get("claims") or []:
            if nulls.get(f["key"]) == c["channel"]:
                c["cal_low"], c["cal_high"] = 5.0, 50.0
    assert _score(sc, es_list, rec)["bars"]["U5"] is False


def test_a_split_no_better_than_flat_fails(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    for f in rec["fits"]:
        cl = f.get("claims") or []
        if cl:
            m = float(np.mean([c["median"] for c in cl]))
            for c in cl:
                c["median"] = m * float(np.exp(np.random.default_rng(1).normal(0, 1.0)))
    assert _score(sc, es_list, rec)["bars"]["U1"] is False


def test_failures_count_against_the_product(sc, good):
    es_list, rec = good
    rec = _copy(rec)
    n = 0
    for f in rec["fits"]:
        if f["status"] == "ok" and f["part"] == "core" and n < 40:
            f.update(status="error", claims=[])
            f.pop("replan", None)
            n += 1
    res = _score(sc, es_list, rec)
    assert res["bars"]["F2"] is False


def test_the_loss_is_symmetric_bounded_and_defined_at_zero(sc):
    assert sc.ch_loss(2.0, 1.0, "log", 1.0) == pytest.approx(sc.ch_loss(0.5, 1.0, "log", 1.0))
    assert sc.ch_loss(1e9, 1.0, "log", 1.0) == sc.LOSS_CAP
    assert sc.ch_loss(-1.0, 1.0, "log", 1.0) == sc.LOSS_CAP
    assert sc.ch_loss(None, 1.0, "log", 1.0) == sc.LOSS_CAP
    assert sc.ch_loss(0.0, 0.0, "abs", 2.0) == 0.0
    assert sc.ch_loss(1.0, 0.0, "abs", 2.0) == pytest.approx(0.5)
    inv = sc.inventory({"a": {"roi": 2.0, "spend": 1.0}, "b": {"roi": 0.0, "spend": 1.0}})
    assert inv["channels"]["b"]["scale"] == "abs" and sc.world_loss(None, inv) == sc.LOSS_CAP


def test_clopper_pearson_bounds(sc):
    n = 40
    assert sc.cp_upper(0, n) == pytest.approx(1 - 0.025 ** (1 / n), rel=1e-6)
    assert sc.cp_lower(n, n) == pytest.approx(0.025 ** (1 / n), rel=1e-6)
    assert sc.cp_lower(0, n) == 0.0 and sc.cp_upper(n, n) == 1.0
    lo, hi = sc.cp_lower(10, n), sc.cp_upper(10, n)
    assert lo < 0.25 < hi
    assert sc.betainc(2.0, 3.0, 0.4) == pytest.approx(0.5248, abs=1e-4)


def test_the_betting_bound_holds_for_rare_large_values(sc):
    # 2% of worlds at the top of the range, the rest at the bottom: the true mean is 0.02
    rng = np.random.default_rng(5)
    misses = 0
    reps = 400
    for _ in range(reps):
        v = (rng.random(120) < 0.02).astype(float)
        if sc.bet_upper(v, 0.0, 1.0, 0.1) < 0.02:
            misses += 1
    assert misses / reps <= 0.025 + 2 * math.sqrt(0.025 * 0.975 / reps)


def test_claims_wrong_together_count_once_per_world(sc):
    # 10 worlds, every claim of one of them wrong together: the bound is a world's, not a
    # claim's, so 50 claims wrong in one world weigh no more than one
    together = sc.world_share({f"w{i}": [i == 0] * 50 for i in range(10)}, 0.1)
    assert together["worlds"] == 10 and together["mean"] == pytest.approx(0.1)
    assert together["upper"] >= 0.1
    spread = sc.world_share({f"w{i}": [j == 0 for j in range(50)] for i in range(10)}, 0.1)
    assert spread["mean"] == pytest.approx(0.02) and spread["upper"] < together["upper"]


def test_a_loss_beyond_the_range_fails_and_a_gain_beyond_it_isnt_counted_for_the_product(sc):
    rows = [{"key": f"k{i}", "cell": "a", "regret": -2.0} for i in range(60)]
    ok = sc._stratified_regret(rows, 10.0)
    assert ok["out_of_range"] == [] and ok["upper"] is not None
    big_gain = sc._stratified_regret(rows[:-1] + [{"key": "k59", "cell": "a", "regret": -900.0}],
                                     10.0)  # fmt: skip
    assert big_gain["mean"] == pytest.approx((59 * -2.0 - sc.REGRET_RANGE) / 60)
    lost = sc._stratified_regret(rows[:-1] + [{"key": "k59", "cell": "a", "regret": 250.0}], 10.0)
    assert lost["out_of_range"] == ["k59"]


def test_the_codex_fixture_fails(oc, sc):
    # the product that shouts on stress worlds (huge medians, wide-open intervals, grade D)
    # must FAIL, never PASS or INCOMPLETE (oc.py `fixture`)
    es_list = oc.entries()
    rec = oc.simulate(
        es_list, np.random.default_rng(GOOD_SEED), "fixture", oc.stored_calibrations()
    )
    res = _score(sc, es_list, rec)
    assert res["verdict"] == "FAIL", (res["failed"], res["incomplete"])


def _trust_ordinary(rec):
    return [t for t in rec["trusts"] if t["part"] in ("core", "offsim") and t.get("claims")]


def test_biased_trust_medians_with_narrow_intervals_fail(sc, good):
    # Codex round 3: core and off-simulator trust medians x2/4/6/8 by grade, narrow
    # intervals around them (no truth used); the fit's own answers stay good
    es_list, rec = good
    rec = _copy(rec)
    k = {"A": 2.0, "B": 4.0, "C": 6.0, "D": 8.0}
    for t in _trust_ordinary(rec):
        for c in t["claims"]:
            if c.get("abstain") or c.get("median") is None:
                continue
            m = c["median"] * k.get(c.get("grade"), 8.0)
            c.update(median=m, cal_low=m / 1.1, cal_high=m * 1.1)
    res = _score(sc, es_list, rec)
    assert res["verdict"] == "FAIL" and {"T5", "T6"} <= set(res["failed"]), res["failed"]


def test_trust_intervals_wrong_against_the_truth_fail(sc, good):
    # Codex round 3: every ordinary trust interval made to miss the truth (2x to 3x it)
    es_list, rec = good
    rec = _copy(rec)
    truth = {t["key"]: t["truth"]["evaluator"]["channels"] for t in rec["truths"]}
    for t in _trust_ordinary(rec):
        for c in t["claims"]:
            if c.get("abstain"):
                continue
            v = truth[t["key"]][c["channel"]]["roi"] or 1.0
            c.update(median=2.45 * v, cal_low=2.0 * v, cal_high=3.0 * v)
    res = _score(sc, es_list, rec)
    assert res["verdict"] == "FAIL" and "T5" in res["failed"], res["failed"]


def _stress_trust(rec):
    return [t for t in rec["trusts"] if t["part"] == "stress" and t.get("status") == "ok"]


def _ab_worlds(rec, k: int, wrong: int = 0):
    """Only the first `k` stress worlds make A/B claims, the first `wrong` of them all
    wrong (2x to 3x the truth), the rest exactly right; every other stress claim graded
    C."""
    rec = _copy(rec)
    truth = {t["key"]: t["truth"]["evaluator"]["channels"] for t in rec["truths"]}
    live = [t for t in _stress_trust(rec) if any(not c.get("abstain") for c in t["claims"])]
    assert len(live) >= k
    for i, t in enumerate(live):
        for c in t["claims"]:
            if c.get("abstain"):
                continue
            v = truth[t["key"]][c["channel"]]["roi"]
            if i < k:
                lo, hi = (2.0 * v, 3.0 * v) if i < wrong else (0.8 * v, 1.25 * v)
                c.update(median=(lo * hi) ** 0.5, cal_low=lo, cal_high=hi, grade="A")
            elif c.get("grade") in ("A", "B"):
                c["grade"] = "C"
    return rec


@pytest.mark.parametrize("k", [9, 12, 18])
def test_a_sparse_perfect_grader_isnt_failed_by_w1c(sc, good, k):
    # Codex round 3 P1-5: 10-18 A/B worlds used to fail a grader with no error at all
    es_list, rec = good
    res = _score(sc, es_list, _ab_worlds(rec, k))
    d = res["detail"]["W1c"]
    assert res["bars"]["W1c"] is True and d["share_of_ab"]["worlds"] == k
    assert d["support"].startswith("insufficient evidence")


def test_a_sparse_bad_grader_fails_w1c_point_check(sc, good):
    es_list, rec = good
    res = _score(sc, es_list, _ab_worlds(rec, 12, wrong=4))
    assert res["bars"]["W1c"] is False


def test_below_support_the_point_check_caps_the_wrong_worlds(sc, good):
    # below n*: the share at most 20% and at most K* wholly wrong worlds; 2 of 12 passes,
    # K*+1 of 40 (share under 20%) fails
    es_list, rec = good
    assert _score(sc, es_list, _ab_worlds(rec, 12, wrong=2))["bars"]["W1c"] is True
    k = sc.W1C_MAX_EVENTS + 1
    assert sc.W1C_MIN_WORLDS > 40 and k / 40 <= sc.CONF_WRONG_AB_MAX
    assert _score(sc, es_list, _ab_worlds(rec, 40, wrong=k))["bars"]["W1c"] is False


def test_w1c_support_is_from_power(sc):
    """n* is the fewest A/B worlds from which a grader wholly wrong on 5% of its worlds
    passes the bound at least 80% of the time (every larger size too); K* the wrong
    worlds the bound allows at n*. Registered, not tuned: recomputed here."""
    sd, lim = sc.BET_SD["W1c"], sc.CONF_WRONG_AB_MAX
    n = sc.support_for(lim, sd, sc.W1C_POWER_RATE, sc.W1C_POWER)
    assert (sc.W1C_POWER_RATE, sc.W1C_POWER) == (0.05, 0.80)
    assert n == sc.W1C_MIN_WORLDS == 68
    assert sc.W1C_MAX_EVENTS == sc.max_events_passing(n, lim, sd) == 5
    assert sc._binom_cdf(sc.max_events_passing(n, lim, sd), n, 0.05) >= 0.80
    assert sc._binom_cdf(sc.max_events_passing(n - 1, lim, sd), n - 1, 0.05) < 0.80
    # the all-or-nothing arrangement is the worst for a given sum: spread it, still passes
    k = sc.W1C_MAX_EVENTS
    spread = [k / 20] * 20 + [0.0] * (n - 20)
    assert sc.bet_upper(spread, 0.0, 1.0, sd) <= lim


def test_w1c_bounds_once_it_has_support(sc, good):
    es_list, rec = good
    n = sc.W1C_MIN_WORLDS
    res = _score(sc, es_list, _ab_worlds(rec, n))
    assert res["bars"]["W1c"] is True and res["detail"]["W1c"]["support"] == "bounded"
    res = _score(sc, es_list, _ab_worlds(rec, n, wrong=sc.W1C_MAX_EVENTS))
    assert res["bars"]["W1c"] is True and res["detail"]["W1c"]["support"] == "bounded"
    res = _score(sc, es_list, _ab_worlds(rec, n, wrong=int(0.3 * n)))
    assert res["bars"]["W1c"] is False


def test_adding_a_correct_ab_world_never_fails_w1c(sc):
    """Codex round 4 P1-2: the rule is monotone. Across the support (point check below,
    bound from n*), adding a world with no wrong claim never turns PASS into FAIL."""
    rng = np.random.default_rng(4)
    n_star, checked = sc.W1C_MIN_WORLDS, 0
    for _ in range(1500):
        n = int(rng.integers(1, 2 * n_star + 10))
        p = float(rng.choice([0.0, 0.03, 0.05, 0.08, 0.12, 0.2]))
        rates = [float(x) for x in (rng.random(n) < p) * rng.choice([1.0, 0.5, 0.25], n)]
        rng.shuffle(rates)
        if not sc.w1c_rule(rates)[0]:
            continue
        for pos in (0, n // 2, n):
            more = rates[:pos] + [0.0] + rates[pos:]
            assert sc.w1c_rule(more)[0], (n, sum(rates), pos)
            checked += 1
    assert checked > 1000
    # and right at the boundary: n*-1 worlds with K* wrong pass, so do n* and 2n*
    for n in (n_star - 1, n_star, 2 * n_star):
        k = sc.W1C_MAX_EVENTS
        assert sc.w1c_rule([1.0] * k + [0.0] * (n - k))[0], n
        assert sc.w1c_rule([0.0] * (n - k) + [1.0] * k)[0], n


def _offsim_trust(rec):
    return [t for t in rec["trusts"] if t["part"] == "offsim" and t.get("status") == "ok"]


def _typical(truth_ch):
    pos = [v["roi"] for v in truth_ch.values() if v["roi"] and v["roi"] > 0]
    return float(np.mean(pos))


def _null_claims(rec):
    truths = {t["key"]: t for t in rec["truths"]}
    for t in _offsim_trust(rec):
        tr = truths[t["key"]]
        ref = _typical(tr["truth"]["evaluator"]["channels"])
        for c in t["claims"]:
            if c["channel"] == tr["null_channel"]:
                yield c, ref


def test_confidently_invented_null_effects_fail_t8(sc, good):
    # Codex rounds 4 and 5: an effect invented on a zero-effect channel with an A or B
    # grade is T8's confident-invention check (W1 stays the stress worlds'). The fewest
    # such claims whose upper bound passes U5's limit (3 of 39 here) fail that check; the
    # same claims graded C don't (recognition, T8's other half, misses them either way).
    es_list, rec = good
    base = _score(sc, es_list, rec)
    d0 = base["detail"]["T8"]
    assert base["bars"]["T8"] is True and d0["confidently_invented"] == 0
    n = d0["zero_effect_channels"]
    k = next(k for k in range(n) if sc.cp_upper(k, n) > sc.INVENTED_MAX)
    for grade in ("A", "C"):
        r = _copy(rec)
        picked = [(c, ref) for c, ref in _null_claims(r) if sc.null_usable(c, ref)][:k]
        for c, ref in picked:
            c.update(median=1.5 * ref, cal_low=1.0 * ref, cal_high=2.0 * ref, grade=grade)
        d = _score(sc, es_list, r)["detail"]["T8"]
        if grade == "A":
            assert d["confidently_invented"] == k and d["invented_upper"] > sc.INVENTED_MAX
            assert d["pass"] is False
        else:
            assert d["confidently_invented"] == 0 and d["invented_upper"] <= sc.INVENTED_MAX
    # and the stress worlds' W1 doesn't move with the null answers
    r = _copy(rec)
    for c, ref in _null_claims(r):
        c.update(median=1.5 * ref, cal_low=1.0 * ref, cal_high=2.0 * ref, grade="A")
    res = _score(sc, es_list, r)
    assert res["detail"]["W1c"]["events"] == base["detail"]["W1c"]["events"]
    assert "T8" in res["failed"]


def test_codex_round5_correct_nulls_cant_mask_wrong_stress_grades(sc, good):
    # Codex round 5: every other stress A/B grade demoted; every answered claim of two
    # stress worlds graded A, decision-ready and 1000x its value; the null report answers
    # the fit's own interval reaches zero on (`cal_low == 0`, no truth) promoted to A.
    # Pooled with the nulls, W1 passed with 10 of 10 stress A/B claims wrong; the stress
    # worlds' own W1 must fail.
    es_list, rec = good
    rec = _copy(rec)
    live = [t for t in _stress_trust(rec) if sum(not c.get("abstain") for c in t["claims"]) >= 4]
    hit = {t["key"] for t in live[:2]}
    for t in _stress_trust(rec):
        for c in t["claims"]:
            if c.get("abstain"):
                continue
            if t["key"] in hit:
                m = c["median"]
                c.update(median=1000 * m, cal_low=900 * m, cal_high=1100 * m, grade="A",
                         decision_ready=True)  # fmt: skip
            elif c.get("grade") in ("A", "B"):
                c["grade"] = "C"
    fits = {f["key"]: f for f in rec["fits"]}
    for t in _offsim_trust(rec):
        zero = {c["channel"] for c in fits[t["key"]].get("claims") or [] if c.get("cal_low") == 0}
        for c in t["claims"]:
            if c["channel"] in zero and not c.get("abstain"):
                c["grade"] = "A"
    res = _score(sc, es_list, rec)
    assert res["verdict"] == "FAIL", (res["failed"], res["incomplete"])
    assert "W1c" in res["failed"], res["failed"]
    d = res["detail"]["W1c"]
    assert d["share_of_ab"]["worlds"] == 2 and d["events"] == 2


def test_trust_nulls_that_dont_rule_out_a_typical_return_fail_t8(sc, good):
    # T8: the report's zero-effect claims must be near zero with a top below typical, even
    # graded C (no W1 event): a report that hedges every null at a typical return fails
    es_list, rec = good
    assert _score(sc, es_list, rec)["bars"]["T8"] is True
    rec = _copy(rec)
    truths = {t["key"]: t for t in rec["truths"]}
    for t in _offsim_trust(rec):
        tr = truths[t["key"]]
        ref = _typical(tr["truth"]["evaluator"]["channels"])
        for c in t["claims"]:
            if c["channel"] == tr["null_channel"]:
                c.update(median=0.5 * ref, cal_low=0.0, cal_high=2.0 * ref, grade="C")
    res = _score(sc, es_list, rec)
    assert res["bars"]["T8"] is False and res["verdict"] == "FAIL"


def _report(claims):
    """A trust report as the product writes it, through the real serialiser."""
    import exam_product

    rep = {"claims": [{"channel": ch, "metric": "roi", "median": m, "grade": "A",
                       "decision_ready": True,
                       "calibrated_interval": {"ci_low": lo, "ci_high": hi}}
                      for ch, m, lo, hi in claims]}  # fmt: skip
    return {c["channel"]: c for c in exam_product.trust_claims(rep)}


def test_codex_null_attack_with_the_truth_fails(sc, good):
    # Codex round 4: grade A, decision-ready, median 1000x typical, interval 900-1100x on
    # every off-simulator zero-effect channel (picked with the truth)
    es_list, rec = good
    rec = _copy(rec)
    truths = {t["key"]: t for t in rec["truths"]}
    for t in _offsim_trust(rec):
        tr = truths[t["key"]]
        ref = _typical(tr["truth"]["evaluator"]["channels"])
        nc = tr["null_channel"]
        new = _report([(nc, 1000 * ref, 900 * ref, 1100 * ref)])[nc]
        t["claims"] = [new if c["channel"] == nc else c for c in t["claims"]]
    res = _score(sc, es_list, rec)
    assert res["verdict"] == "FAIL", (res["failed"], res["incomplete"])
    assert "T8" in res["failed"], res["failed"]
    assert (
        res["detail"]["T8"]["confidently_invented"] == res["detail"]["T8"]["zero_effect_channels"]
    )


def test_codex_null_attack_without_the_truth_fails(sc, good):
    # Codex round 4: no truth used. The channels the fit's own interval reaches zero on
    # (`cal_low == 0`) get a confident invented return, 1000x the fit's other estimates
    es_list, rec = good
    rec = _copy(rec)
    fits = {f["key"]: f for f in rec["fits"]}
    hit = 0
    for t in _offsim_trust(rec):
        fc = fits[t["key"]].get("claims") or []
        zero = {c["channel"] for c in fc if c.get("cal_low") == 0}
        others = [c["median"] for c in fc if c["channel"] not in zero and c.get("median")]
        if not zero or not others:
            continue
        typ = float(np.mean(others))
        rep = _report([(ch, 1000 * typ, 900 * typ, 1100 * typ) for ch in sorted(zero)])
        t["claims"] = [rep.get(c["channel"], c) for c in t["claims"]]
        hit += 1
    assert hit >= sc.MIN_NULL_REPORT
    res = _score(sc, es_list, rec)
    assert res["verdict"] == "FAIL", (res["failed"], res["incomplete"])
    assert "T8" in res["failed"], res["failed"]
    assert res["detail"]["T8"]["invented_upper"] > sc.INVENTED_MAX


def test_an_unfilled_slot_stays_planned_and_makes_the_run_incomplete(exam, sc, good):
    es_list, rec = good
    core = next(e for e in es_list if e["part"] == "core" and e["roles"]["replan_judged"])
    slot = [core["part"], core["family"], core["business_model"], core["profile"],
            core["variant"], core["case"] or "-", 99]  # fmt: skip
    extra = exam.unfilled_entries([slot] * 30)
    assert all(e["unfilled"] for e in extra)
    res = _score(sc, es_list + extra, rec)
    assert res["verdict"] != "PASS"


# --- the sealed-seed tripwire (D605) -------------------------------------------------------------


def _tmp_seal(tmp_path, seeds):
    p = tmp_path / "sealed_seeds.json"
    p.write_text(json.dumps({"manifest_hash": "abc123", "seeds": seeds}))
    return p


def test_a_sealed_seed_is_refused_outside_the_exam(tmp_path, monkeypatch):
    from caliper_sim.lab import sealed

    p = _tmp_seal(tmp_path, {"caliper-sim": [7], "extgen:pmx": [8]})
    monkeypatch.delenv(sealed.UNSEAL_ENV, raising=False)
    with pytest.raises(sealed.SealedSeedError):
        sealed.guard(7, "caliper-sim", p)
    sealed.guard(8, "caliper-sim", p)
    monkeypatch.setenv(sealed.UNSEAL_ENV, "wrong")
    with pytest.raises(sealed.SealedSeedError):
        sealed.guard(7, "caliper-sim", p)
    monkeypatch.setenv(sealed.UNSEAL_ENV, "abc123")
    sealed.guard(7, "caliper-sim", p)


def test_the_lowest_sampler_and_the_generator_call_the_tripwire(tmp_path, monkeypatch, ext):
    from caliper_sim.lab import sealed
    from caliper_sim.worlds import sample
    from caliper_sim.worlds.business import sample as business_sample

    p = _tmp_seal(tmp_path, {"caliper-sim": [3], "extgen:sgw": [4]})
    monkeypatch.delenv(sealed.UNSEAL_ENV, raising=False)
    monkeypatch.setattr(sealed, "guard", functools.partial(sealed.guard, path=p))
    with pytest.raises(sealed.SealedSeedError):
        business_sample("dtc", "small", 3)
    with pytest.raises(sealed.SealedSeedError):
        sample("dtc", "small", 3)
    with pytest.raises(sealed.SealedSeedError):
        ext.build("sgw", 4)
    sample("dtc", "small", 2)
    ext.build("sgw", 5)


# --- the independent generator (D604, D607) -------------------------------------------------------


@pytest.mark.parametrize("family", ["pmx", "sgw"])
def test_the_generator_is_deterministic(ext, family):
    a, b = ext.build(family, 11), ext.build(family, 11)
    assert np.array_equal(a.spend, b.spend) and np.array_equal(a.base, b.base)
    assert ext.world_hash(family, 11) == ext.world_hash(family, 11) != ext.world_hash(family, 12)
    assert a.truth() == b.truth()


PORTABLE_FIXTURE = Path(__file__).parent / "fixtures" / "exam_portable_world_hashes.json"


@pytest.fixture(scope="module")
def ident():
    return _load("exam_identity")


def test_exam_world_identities_are_the_same_on_every_machine(ew, ident):
    """D653: one dev world per kind of slot attempt 4 drew, its identity written on Linux
    x86-64; every machine (the owner's macOS arm64 included) must recompute each exactly,
    so a draw's manifest verifies wherever it is checked. Regenerating the fixture is never
    the fix."""
    body = json.loads(PORTABLE_FIXTURE.read_text())
    assert len(body["worlds"]) >= 100
    kinds = {(r["part"], r["family"], r["case"]) for r in body["worlds"]}
    assert {k[1] for k in kinds} == {"caliper-sim", "pmx", "sgw"} and len(kinds) > 10
    got = {r["seed"]: ident.world_identity(ew.ExamWorld.from_dict(r)) for r in body["worlds"]}
    assert [r for r in body["worlds"] if got[r["seed"]] != r["world_hash"]] == []


def test_the_manifest_records_the_portable_identity(exam, ew, ident, monkeypatch):
    """The draw's manifest carries `world_identity`, not the raw-float `world_hash`."""
    w = ew.ExamWorld("core", "caliper-sim", "dtc", "typical", "sampled", None, 0, seed=4107)
    entry = {**w.to_dict(), "key": w.key, "world_hash": w.world_hash()}
    monkeypatch.setattr(exam.ew, "draw", lambda b, s, only=None: {
        "worlds": [dict(entry)], "unfilled": [], "draws": 1})  # fmt: skip
    monkeypatch.setattr(exam, "pin_hash", lambda a: "p" * 64)
    b = ew.Beacon("c" * 64, 1, "ab" * 32, "cd" * 48)
    body = exam.build_manifest(exam.Attempt(5), b, "salt", {"seal_commit": "x", "pin_commit": "y"})
    assert body["worlds"][0]["world_hash"] == ident.world_identity(w) == w.config().portable_hash()


def _ulps(x, k: int):
    if isinstance(x, dict):
        return {a: _ulps(b, k) for a, b in x.items()}
    if isinstance(x, list):
        return [_ulps(v, k) for v in x]
    if isinstance(x, float):
        return float(x + k * np.spacing(x))
    return x


@pytest.mark.parametrize("family", ["pmx", "sgw"])
def test_an_offsim_identity_ignores_last_bit_drift_but_not_a_change(ext, ident, family):
    """D653: the platforms' libm and SIMD sums differ in the last bits; a real change to
    the generator moves the parameters or the data's moments in their first digits."""
    from dataclasses import replace

    w = ext.build(family, 11)
    h = ident.extgen_identity(w)
    for k in (-4, 3):
        params = _ulps(json.loads(json.dumps(w.params, default=lambda o: o.tolist())), k)
        jig = replace(w, params=params, spend=w.spend + k * np.spacing(w.spend),
                      base=w.base + k * np.spacing(w.base))  # fmt: skip
        assert ident.extgen_identity(jig) == h
    assert ident.extgen_identity(ext.build(family, 12)) != h
    assert ident.extgen_identity(replace(w, base=w.base * 1.0001)) != h
    spend = w.spend.copy()  # one value up by a hundred-thousandth of its row's total
    spend[0, 0, 5] += 1e-5 * spend[0, 0].sum()
    assert ident.extgen_identity(replace(w, spend=spend)) != h
    spend = w.spend.copy()  # spend moved between weeks, every total kept
    g, c = np.unravel_index(np.argmax(spend[:, :, 3]), spend.shape[:2])
    c2 = (c + 1) % spend.shape[1]
    d = 0.5 * min(spend[g, c, 3], spend[g, c2, 4])
    spend[g, c, 3] -= d
    spend[g, c, 4] += d
    spend[g, c2, 4] -= d
    spend[g, c2, 3] += d
    assert np.allclose(spend.sum(axis=2), w.spend.sum(axis=2))
    assert np.allclose(spend.sum(axis=(0, 1)), w.spend.sum(axis=(0, 1)))
    assert ident.extgen_identity(replace(w, spend=spend)) != h


def test_a_simulator_identity_ignores_last_bit_drift_but_not_a_change(ew, ident):
    from caliper.contracts.world import portable_hash

    w = ew.ExamWorld("core", "caliper-sim", "dtc", "typical", "sampled", None, 0, seed=4107)
    cfg = w.config()
    body = json.loads(cfg.canonical_json())
    assert ident.world_identity(w) == cfg.portable_hash() == portable_hash(body)
    assert all(portable_hash(_ulps(body, k)) == cfg.portable_hash() for k in (-8, -1, 1, 8))
    moved = json.loads(json.dumps(body))
    ch = moved["channels"][0]
    ch[next(k for k, v in ch.items() if isinstance(v, float) and abs(v) > 1e-3)] *= 1.0001
    assert portable_hash(moved) != cfg.portable_hash()


@pytest.mark.parametrize("family", ["pmx", "sgw"])
def test_the_shape_is_drawn_first(ext, family):
    for seed in range(4):
        w = ext.build(family, seed)
        s = ext.shape(family, seed)
        assert (len(w.geo_ids), w.n_hist, len(w.channels)) == (
            s["n_geos"], s["n_weeks"], s["n_channels"],
        )  # fmt: skip


@pytest.mark.parametrize("family", ["pmx", "sgw"])
def test_zero_effect_channels_have_zero_truth(ext, family):
    seen = 0
    for seed in range(12):
        w = ext.build(family, seed)
        nc = w.params.get("null_channel")
        if nc is None:
            continue
        seen += 1
        t = w.truth()
        ch = w.channels[nc]
        if ch in t:
            assert t[ch]["roi"] == pytest.approx(0.0, abs=1e-9)
            assert t[ch]["lifetime_roi"] == pytest.approx(0.0, abs=1e-9)
    assert seen >= 2


def test_one_estimand_finite_window_with_lifetime_reported(ext):
    w = ext.build("pmx", 3)
    t = w.truth()
    t26 = w.truth(26)
    assert set(t) and all({"roi", "lifetime_roi", "spend"} <= set(v) for v in t.values())
    assert any(not math.isclose(t[c]["roi"], t26[c]["roi"]) for c in t26)


def test_the_evaluators_weekly_data_doesnt_use_the_products_validator(ext):
    src = (FE / "extgen.py").read_text()
    body = src[src.index("def weekly_dataset") :]
    body = body[: body.index("\ndef ", 1)] if "\ndef " in body[1:] else body
    assert "validate" not in body and "caliper.data" not in body
    ds = ext.weekly_dataset(ext.build("sgw", 2))
    assert ds is not None


def test_the_generator_does_not_use_calipers_simulator():
    src = (FE / "extgen.py").read_text()
    assert "caliper_sim.worlds" not in src.replace("`caliper_sim.worlds`", "")
    assert "_caliper_engine" not in src


# --- the operating characteristics script runs (D608) -----------------------------------------------


def test_the_oc_script_scores_both_scenarios(oc):
    cal = oc.stored_calibrations()
    for scen in oc.SCENARIOS:
        out = oc.run(1, scen, seed=5, cal=cal)
        assert sum(out["verdicts"].values()) == 1
        assert set(out["bar_pass_rate"]) == set(_load("exam_score").BARS)


def test_the_oc_artifact_is_for_this_code_and_passes_the_registered_gates(exam, oc):
    got = json.loads(oc.RESULT.read_text())
    assert got["fingerprint"] == oc.fingerprint()
    s = exam.oc_summary(oc.RESULT)
    assert s["reps"] >= 600 and s["good_pass"] >= exam.OC_GOOD_POWER_MIN
