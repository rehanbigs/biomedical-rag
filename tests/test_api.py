"""API tests with a fake pipeline: they exercise auth, scopes, rate limiting,
validation and caching without loading models or calling an LLM."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from rag import RAGResult


class FakeEmbedder:
    def encode_query(self, text):
        v = np.ones(4, dtype=np.float32) * (len(text) % 7 + 1)
        v[0] += hash(text) % 5
        return v / np.linalg.norm(v)


class FakePipeline:
    def __init__(self):
        self.embedder = FakeEmbedder()
        self.bm25 = type("B", (), {"idf": {}})()
        self.lookup = {111: "Yersinia pestis is the causative bacteria of the plague."}
        self.calls = 0

    def answer(self, question, k=5, mode="hybrid"):
        self.calls += 1
        if "boom" in question:
            raise RuntimeError("provider down")
        return RAGResult(question, "Yersinia pestis [111].", [111], [111], False, timings_ms={"llm": 1.0})


@pytest.fixture
def client(monkeypatch):
    app_module.state.clear()
    app_module.state["pipeline"] = FakePipeline()
    with TestClient(app_module.app) as c:
        yield c


def token(client, user="researcher", pw="researcher-pass", scope=None):
    data = {"username": user, "password": pw}
    if scope:
        data["scope"] = scope
    r = client.post("/token", data=data)
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_chat_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/token" in r.text and "/ask" in r.text


def test_health_is_public(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200


def test_wrong_password_and_unknown_user_look_identical(client):
    a = client.post("/token", data={"username": "researcher", "password": "nope"})
    b = client.post("/token", data={"username": "nobody", "password": "nope"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_ask_requires_a_token(client):
    r = client.post("/ask", json={"question": "Which bacteria caused plague?"})
    assert r.status_code == 401 and r.headers["WWW-Authenticate"].startswith("Bearer")


def test_tampered_token_is_rejected(client):
    h = token(client)
    bad = {"Authorization": h["Authorization"][:-3] + "abc"}
    assert client.post("/ask", json={"question": "q?"}, headers=bad).status_code == 401


def test_ask_answers_with_citation_and_then_hits_cache(client):
    h = token(client)
    r1 = client.post("/ask", json={"question": "Which bacteria caused plague?"}, headers=h)
    assert r1.status_code == 200 and r1.json()["citations"][0]["id"] == 111 and r1.json()["cache"] is None
    r2 = client.post("/ask", json={"question": "which bacteria caused plague"}, headers=h)
    assert r2.json()["cache"] == "exact" and app_module.state["pipeline"].calls == 1
    assert "X-Request-ID" in r2.headers


def test_scopes_are_enforced(client):
    h = token(client)                                  # researcher has only "ask"
    assert client.get("/metrics", headers=h).status_code == 403
    admin = token(client, "admin", "admin-pass")
    assert client.get("/metrics", headers=admin).status_code == 200


def test_least_privilege_token_request(client):
    h = token(client, "admin", "admin-pass", scope="ask")   # admin asks for "ask" only
    assert client.get("/metrics", headers=h).status_code == 403


def test_logout_revokes_token(client):
    h = token(client)
    assert client.post("/logout", headers=h).status_code == 200
    assert client.post("/ask", json={"question": "q?"}, headers=h).status_code == 401


def test_validation_errors_are_422(client):
    h = token(client)
    assert client.post("/ask", json={"question": ""}, headers=h).status_code == 422
    assert client.post("/ask", json={"question": "q?", "k": 50}, headers=h).status_code == 422
    assert client.post("/ask", json={"question": "q?", "mode": "magic"}, headers=h).status_code == 422


def test_rate_limit_returns_429_with_retry_after(client):
    h = token(client)
    codes = [client.post("/ask", json={"question": f"question number {i}?"}, headers=h).status_code
             for i in range(12)]
    assert codes.count(429) >= 1
    r = client.post("/ask", json={"question": "one more?"}, headers=h)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_provider_failure_becomes_503_not_a_stack_trace(client):
    h = token(client)
    r = client.post("/ask", json={"question": "boom?"}, headers=h)
    assert r.status_code == 503 and "Traceback" not in r.text and r.headers["Retry-After"] == "30"


def test_expired_token_is_rejected(client, monkeypatch):
    import auth
    from auth import USERS, create_access_token
    real = time.time
    monkeypatch.setattr(auth.time, "time", lambda: real() - 3600)      # issue a token "an hour ago"
    old = create_access_token(USERS["researcher"])
    monkeypatch.setattr(auth.time, "time", real)
    r = client.post("/ask", json={"question": "q?"}, headers={"Authorization": f"Bearer {old}"})
    assert r.status_code == 401
