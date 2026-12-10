def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["chunks"] > 0


def test_ask_returns_cited_answer(client):
    r = client.post("/ask", json={"question": "How long is the probation period?"})
    body = r.json()
    assert r.status_code == 200 and "3 months" in body["answer"]
    assert body["sources"][0]["file"] == "onboarding_guide.md"
    assert "X-Request-ID" in r.headers


def test_ask_abstains(client):
    body = client.post("/ask", json={"question": "Who is the current CEO of the company?"}).json()
    assert body["abstained"] is True and body["sources"] == []


def test_validation_rejects_bad_input(client):
    assert client.post("/ask", json={"question": "ab"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_request_id_is_echoed(client):
    r = client.get("/health", headers={"x-request-id": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_upstream_failure_returns_502(client):
    def boom(*a, **k):
        raise RuntimeError("db down")

    client.app.state.chain.ask = boom
    assert client.post("/ask", json={"question": "anything here"}).status_code == 502


def test_ingest_endpoint(client):
    r = client.post("/ingest")
    assert r.status_code == 200 and r.json()["chunks"] > 0
