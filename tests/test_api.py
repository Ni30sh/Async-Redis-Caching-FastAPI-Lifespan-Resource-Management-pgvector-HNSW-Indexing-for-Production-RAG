from fastapi.testclient import TestClient

import api


class FakeAsyncRedis:
    def __init__(self):
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}
        self.closed = False

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value
        self.ttls[key] = ex
        return True

    async def ping(self):
        return True

    async def aclose(self):
        self.closed = True


class FailingAsyncRedis(FakeAsyncRedis):
    async def get(self, key: str):
        raise ConnectionError("redis unavailable")

    async def set(self, key: str, value: str, ex: int | None = None):
        raise ConnectionError("redis unavailable")

    async def ping(self):
        raise ConnectionError("redis unavailable")


class FakeVectorStore:
    def count(self) -> int:
        return 42


def _mock_dependencies(monkeypatch, fake_redis: FakeAsyncRedis):
    monkeypatch.setattr(api, "create_redis_client", lambda *args, **kwargs: fake_redis)
    monkeypatch.setattr(
        api,
        "init_rag_services",
        lambda: ("embedder", FakeVectorStore(), "llm"),
    )


def test_create_redis_client_uses_max_connections_10():
    client = api.create_redis_client("redis://localhost:6379/0")
    assert client.connection_pool.max_connections == 10


def test_answer_endpoint_returns_answer_and_source_references(monkeypatch):
    fake_redis = FakeAsyncRedis()
    _mock_dependencies(monkeypatch, fake_redis)
    monkeypatch.setattr(
        api,
        "retrieve",
        lambda *args, **kwargs: [
            {
                "id": "chunk-1",
                "content": "Support is open weekdays from 08:00 to 18:00 UTC.",
                "metadata": {"source": "support_hours.txt", "page": 0},
                "similarity": 0.91,
            }
        ],
    )
    monkeypatch.setattr(api, "generate_answer", lambda *args: "Support is open weekdays.")

    with TestClient(api.app) as client:
        response = client.post(
            "/answer",
            json={"question": "When is support open?", "top_k": 3},
        )

    assert fake_redis.closed is True
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Support is open weekdays."
    assert payload["cache_hit"] is False
    assert isinstance(payload["latency_ms"], float)
    assert payload["latency_ms"] >= 0
    assert payload["sources"] == [
        {
            "id": "chunk-1",
            "source": "support_hours.txt",
            "page": 0,
            "similarity": 0.91,
        }
    ]


def test_ask_endpoint_caches_normalized_query_with_ttl_and_skips_rag_on_hit(monkeypatch):
    fake_redis = FakeAsyncRedis()
    _mock_dependencies(monkeypatch, fake_redis)
    calls = {"retrieve": 0, "generate": 0}

    def fake_retrieve(*args, **kwargs):
        calls["retrieve"] += 1
        return [
            {
                "id": "chunk-1",
                "content": "Support is open weekdays from 08:00 to 18:00 UTC.",
                "metadata": {"source": "support_hours.txt", "page": 0},
                "similarity": 0.91,
            }
        ]

    def fake_generate(*args):
        calls["generate"] += 1
        return "Support is open weekdays from 08:00 to 18:00 UTC."

    monkeypatch.setattr(api, "retrieve", fake_retrieve)
    monkeypatch.setattr(api, "generate_answer", fake_generate)

    with TestClient(api.app) as client:
        first = client.post(
            "/ask",
            json={"question": "  When Is Support Open?  ", "top_k": 3},
        )
        second = client.post(
            "/ask",
            json={"question": "when is support open?", "top_k": 3},
        )
        different_k = client.post(
            "/ask",
            json={"question": "when is support open?", "top_k": 5},
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert different_k.status_code == 200

    first_json = first.json()
    second_json = second.json()
    diff_k_json = different_k.json()

    assert first_json["cache_hit"] is False
    assert second_json["cache_hit"] is True
    assert diff_k_json["cache_hit"] is False
    assert second_json["answer"] == first_json["answer"]
    assert second_json["sources"] == first_json["sources"]
    assert calls == {"retrieve": 2, "generate": 2}

    expected_key = api.build_cache_key("when is support open?", 3)
    assert expected_key in fake_redis.store
    assert fake_redis.ttls[expected_key] == 900
    assert fake_redis.closed is True


def test_ask_endpoint_degrades_gracefully_when_redis_fails(monkeypatch):
    failing_redis = FailingAsyncRedis()
    _mock_dependencies(monkeypatch, failing_redis)
    monkeypatch.setattr(
        api,
        "retrieve",
        lambda *args, **kwargs: [
            {
                "id": "chunk-1",
                "content": "API rate limit is 120 requests per minute.",
                "metadata": {"source": "api_limits.txt"},
                "similarity": 0.88,
            }
        ],
    )
    monkeypatch.setattr(api, "generate_answer", lambda *args: "120 requests per minute.")

    with TestClient(api.app) as client:
        response = client.post("/ask", json={"question": "What is the API rate limit?"})
        health = client.get("/health")

    assert response.status_code == 200
    assert response.json()["cache_hit"] is False
    assert response.json()["answer"] == "120 requests per minute."
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "redis_connected": False,
        "documents_indexed": 42,
    }
    assert failing_redis.closed is True
