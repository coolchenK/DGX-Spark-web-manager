import json

import httpx
import pytest
import respx
import zstandard
from app.api import gateway
from app.models import Deployment


def enable(client):
    client.app.state.settings.magpie_enabled = True
    client.app.state.settings.magpie_bridge_key = "internal-local-key-not-a-client-key"


def test_native_keys_and_streaming_go_to_magpie_without_panel_secrets(client):
    enable(client)
    with respx.mock() as mock:
        route = mock.post("http://127.0.0.1:3425/v1/chat/completions").respond(
            200,
            content=b'data: {"ok":true}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )
        response = client.post(
            "/v1/chat/completions",
            json={"model": "dgx/local", "stream": True},
            headers={
                "Authorization": "Bearer sk-magpie-key-example",
                "Cookie": "dgx_session=private",
                "X-CSRF-Token": "private",
                "X-Forwarded-For": "127.0.0.1",
            },
        )
    assert response.status_code == 200 and "[DONE]" in response.text
    forwarded = route.calls[0].request
    assert forwarded.headers["authorization"] == "Bearer sk-magpie-key-example"
    assert forwarded.headers["x-forwarded-for"] == "192.0.2.1"
    assert "cookie" not in forwarded.headers and "x-csrf-token" not in forwarded.headers
    assert response.headers["x-accel-buffering"] == "no"


def test_invalid_native_key_is_not_trusted_as_local(client):
    enable(client)
    with respx.mock() as mock:
        mock.get("http://127.0.0.1:3425/v1/models").respond(401, json={"error": "invalid key"})
        assert (
            client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
        )


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("session_header", [
    "session_id", "session-id", "X-Session-ID", "X-Magpie-Session",
    "X-OpenCode-Session", "X-Session-Affinity", "X-Claude-Code-Session-ID",
    "X-Conversation-ID", "X-DeepSeek-Harness-Session-ID",
])
def test_independent_tasks_keep_session_identity_through_magpie(client, endpoint, session_header):
    enable(client)
    content = [{"role": "user", "content": "<environment_context>shared</environment_context>"}]
    body = {
        "model": "group/tasks",
        "input" if endpoint.endswith("responses") else "messages": content,
    }
    with respx.mock() as mock:
        route = mock.post("http://127.0.0.1:3425" + endpoint).respond(200, json={"ok": True})
        for session in ("task-a", "task-b"):
            response = client.post(endpoint, json=body, headers={
                "Authorization": "Bearer sk-magpie-key-example",
                session_header: session,
                "Cookie": "dgx_session=private",
                "X-Magpie-Account": "unrequested-account-pin",
            })
            assert response.status_code == 200
    assert [call.request.headers[session_header] for call in route.calls] == ["task-a", "task-b"]
    assert route.calls[0].request.content == route.calls[1].request.content
    for call in route.calls:
        assert "cookie" not in call.request.headers
        assert "x-magpie-account" not in call.request.headers


def test_bridge_requires_secret_and_never_discovers_upstream(client, monkeypatch):
    enable(client)
    monkeypatch.setattr(
        gateway,
        "resolve_upstream_gateway",
        lambda *a: (_ for _ in ()).throw(AssertionError("loop")),
    )
    assert client.get("/_magpie/local/v1/models").status_code == 401
    headers = {"Authorization": "Bearer " + client.app.state.settings.magpie_bridge_key}
    with client.app.state.database.session_factory() as db:
        db.add(
            Deployment(
                name="Local",
                runtime="vllm",
                endpoint_url="http://127.0.0.1:8003",
                api_model_name="local",
                status="running",
                health="healthy",
                managed=False,
                config={},
                capabilities=["chat"],
            )
        )
        db.commit()
    response = client.get("/_magpie/local/v1/models", headers=headers)
    assert response.status_code == 200
    assert [m["id"] for m in response.json()["data"]] == ["local"]
    unknown = client.post(
        "/_magpie/local/v1/chat/completions",
        json={"model": "stopped", "messages": []},
        headers=headers,
    )
    assert unknown.status_code == 404
    assert client.get("/_magpie/local/api/providers", headers=headers).status_code == 404


def test_legacy_keys_keep_existing_local_authentication(authenticated_client):
    client = authenticated_client
    enable(client)
    key = client.post("/api/keys", json={"name": "legacy"}).json()["key"]
    assert client.get("/v1/models", headers={"Authorization": "Bearer dgx_bad"}).status_code == 401
    with respx.mock() as mock:
        response = client.get("/v1/models", headers={"Authorization": "Bearer " + key})
        assert response.status_code == 200
        assert not mock.calls


def test_unavailable_magpie_returns_bounded_error(client):
    enable(client)
    with respx.mock() as mock:
        mock.get("http://127.0.0.1:3425/v1/models").mock(side_effect=httpx.ConnectError("private"))
        response = client.get("/v1/models")
    assert response.status_code == 502 and "private" not in response.text


@pytest.mark.parametrize("suffix", ["lite", "compact"])
def test_legacy_response_subpaths_authenticate_before_forwarding(client, suffix):
    enable(client)
    with respx.mock() as mock:
        response = client.post(
            "/v1/responses/" + suffix, headers={"authorization": "Bearer dgx_bad"}
        )
        assert response.status_code == 401 and not mock.calls


def test_legacy_lite_alias_streams_encoded_body_with_lite_header(authenticated_client):
    client = authenticated_client
    enable(client)
    client.app.state.settings.magpie_gateway_key = "internal"
    key = client.post("/api/keys", json={"name": "legacy"}).json()["key"]
    body = zstandard.ZstdCompressor().compress(b'{"model":"gpt-6.2-astra","stream":true}')
    with respx.mock() as mock:
        route = mock.post("http://127.0.0.1:3425/v1/responses?x=1").respond(
            200, content=b"data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )
        res = client.post(
            "/v1/responses/lite?x=1",
            content=body,
            headers={
                "authorization": "Bearer " + key,
                "content-encoding": "zstd",
            },
        )
    assert res.status_code == 200 and "[DONE]" in res.text
    req = route.calls.last.request
    assert req.headers["authorization"] == "Bearer internal"
    assert req.headers["x-openai-internal-codex-responses-lite"] == "true"
    assert req.content == body and req.headers["content-encoding"] == "zstd"


def test_gpt_compact_returns_sealed_checkpoint(client):
    enable(client)
    user = {"role": "user", "content": "Remember green"}
    items = [user, {"role": "assistant", "content": "OK"}]
    seal = {"type": "compaction", "encrypted_content": "opaque"}
    event = {"type": "response.completed", "response": {"id": "r1", "output": [seal]}}
    body = {"model": "zeroclover/gpt-6.2-sol", "input": items, "instructions": "test"}
    with respx.mock() as mock:
        route = mock.post("http://127.0.0.1:3425/v1/responses").respond(
            200,
            content=("data: " + json.dumps(event) + "\r\n\r\n").encode(),
            headers={"content-type": "text/event-stream", "x-request-id": "rid"},
        )
        res = client.post(
            "/v1/responses/compact",
            headers={"Authorization": "Bearer native", "content-encoding": "zstd"},
            content=zstandard.ZstdCompressor().compress(json.dumps(body).encode()),
        )
    req = route.calls.last.request
    assert "content-encoding" not in req.headers
    assert req.headers["authorization"] == "Bearer native"
    assert json.loads(req.content) == {
        **body,
        "input": [*items, {"type": "compaction_trigger"}],
        "stream": True,
    }
    assert res.status_code == 200 and res.headers["x-request-id"] == "rid"
    assert res.json() == {"id": "r1", "object": "response.compaction", "output": [user, seal]}


def test_compact_preserves_native_endpoint_and_rejects_partial_stream(client):
    enable(client)
    with respx.mock() as mock:
        mock.post("http://127.0.0.1:3425/v1/responses/compact").respond(429, json={"error": "busy"})
        mock.post("http://127.0.0.1:3425/v1/responses").respond(200, content=b"data: [DONE]\n\n")
        for model, status in [("another/model", 429), ("gpt-6.2-astra", 502)]:
            res = client.post(
                "/v1/responses/compact",
                json={"model": model, "input": "test"},
                headers={"Authorization": "Bearer native"},
            )
            assert res.status_code == status


def test_legacy_inference_is_authenticated_before_magpie(authenticated_client):
    client = authenticated_client
    enable(client)
    client.app.state.settings.magpie_gateway_key = "sk-magpie-key-internal"
    key = client.post("/api/keys", json={"name": "legacy"}).json()["key"]
    with respx.mock() as mock:
        upstream = mock.post("http://127.0.0.1:3425/v1/chat/completions").respond(
            200, json={"choices": []}
        )
        assert (
            client.post(
                "/v1/chat/completions", json={}, headers={"Authorization": "Bearer dgx_bad"}
            ).status_code
            == 401
        )
        assert not mock.calls
        response = client.post(
            "/v1/chat/completions",
            json={"model": "local", "messages": []},
            headers={
                "Authorization": "Bearer " + key,
                "X-API-Key": "wrong",
                "session_id": "legacy-task",
            },
        )
    assert response.status_code == 200
    assert upstream.calls[0].request.headers["authorization"] == "Bearer sk-magpie-key-internal"
    assert "x-api-key" not in upstream.calls[0].request.headers
    assert upstream.calls[0].request.headers["session_id"] == "legacy-task"


def test_live_local_route_works_before_magpie_catalog_refresh(client):
    enable(client)
    with client.app.state.database.session_factory() as db:
        db.add(
            Deployment(
                name="New local",
                runtime="vllm",
                endpoint_url="http://127.0.0.1:8011",
                api_model_name="new-local",
                status="running",
                health="healthy",
                managed=False,
                config={},
                capabilities=["chat"],
            )
        )
        db.commit()
    with respx.mock() as mock:
        route = mock.post("http://127.0.0.1:3425/v1/chat/completions").respond(
            200, json={"choices": []}
        )
        response = client.post(
            "/v1/chat/completions",
            json={"model": "new-local", "messages": []},
            headers={"Authorization": "Bearer sk-magpie-key-example"},
        )
    assert response.status_code == 200
    import json

    assert json.loads(route.calls[0].request.content)["model"] == "dgx-local/new-local"
