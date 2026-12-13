import pytest

from caliper.auth import issue, resolve, revoke
from caliper.contracts import Actor
from caliper.db.models import ApiToken

pytestmark = pytest.mark.db


def test_tokens_resolve_and_revoke(session):
    tok = issue(session, Actor(kind="agent", id="a1"), created_by="test")
    assert tok.startswith("crf_")
    assert resolve(session, tok) == Actor(kind="agent", id="a1")
    assert resolve(session, tok + "x") is None and resolve(session, None) is None
    row = session.query(ApiToken).filter_by(actor_id="a1").one()
    assert tok not in row.token_hash  # only the hash is stored
    assert revoke(session, row.id) and resolve(session, tok) is None
