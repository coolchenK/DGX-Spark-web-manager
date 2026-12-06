from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
import respx
from app.api.image_share import COOKIE, PREFIX
from app.models import ApiKey, Deployment, TaskRecord
from app.security import create_api_key, hash_api_key


@pytest.fixture
def studio(client):
    client.app.state.task_engine.stop()
    keys = [create_api_key(), create_api_key()]
    with client.app.state.database.session_factory() as db:
        db.add_all(
            [
                ApiKey(name=f"friend {i}", prefix=k[:12], key_hash=hash_api_key(k))
                for i, k in enumerate(keys)
            ]
        )
        model = Deployment(
            name="Qwen Image",
            runtime="viggle",
            status="running",
            managed=True,
            endpoint_url="http://127.0.0.1:8123",
            api_model_name="qwen-image",
            config={
                "model_path": "/m/models--abenzerps--Qwen-Image-2.1-Turbo-Quantized/snapshots/t"
            },
        )
        db.add(model)
        db.add(
            Deployment(
                name="private chat",
                api_model_name="private-chat",
                runtime="vllm",
                status="running",
                managed=True,
                endpoint_url="http://127.0.0.1:8123",
                config={},
            )
        )
        db.add(
            Deployment(
                name="offline image",
                api_model_name="offline-image",
                runtime="viggle",
                status="stopped",
                managed=True,
                endpoint_url="http://127.0.0.1:8123",
                config={},
            )
        )
        db.commit()
        did = model.id
    return client, keys, did


def login(client, key):
    response = client.post(PREFIX + "/session", headers={"Authorization": "Bearer " + key})
    assert response.status_code == 200, response.text
    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]
    return response


def submit(client, did):
    result = client.post(PREFIX + "/images", json={"deployment_id": did, "prompt": "A blue teapot"})
    assert result.status_code == 202, result.text
    return result.json()["id"]


def test_share_auth_is_not_admin_and_cookie_contains_no_raw_key(studio):
    c, keys, did = studio
    assert c.get(PREFIX + "/session").status_code == 401
    assert c.post(PREFIX + "/session", headers={"Authorization": "Bearer wrong"}).status_code == 401
    response = login(c, keys[0])
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "SameSite=strict" in response.headers["set-cookie"]
    assert f"Path={PREFIX}" in response.headers["set-cookie"]
    payload = c.app.state.session_manager.load(c.cookies[COOKIE])
    assert keys[0] not in str(payload)
    assert payload["role"] == "image-share"
    assert c.get("/api/deployments").status_code == 401
    assert c.get("/api/images").status_code == 401
    assert c.get("/api/tasks").status_code == 401
    assert c.post("/api/images/models/" + did + "/activate").status_code == 401
    catalog = c.get(PREFIX + "/models").json()
    assert len(catalog) == 1 and catalog[0]["id"] == did
    assert set(catalog[0]) == {"id", "name", "runtime", "status", "image_studio"}
    csrf = c.headers.pop("X-CSRF-Token")
    assert c.post(PREFIX + "/images", json={"deployment_id": did, "prompt": "x"}).status_code == 403
    c.headers["X-CSRF-Token"] = csrf
    tid = submit(c, did)
    with c.app.state.database.session_factory() as db:
        task = db.get(TaskRecord, tid)
        assert task.input_json["image_owner"] and keys[0] not in str(task.input_json)
        assert task.input_json["request"]["steps"] == 8
    assert c.delete(PREFIX + "/session").status_code == 204
    assert c.get(PREFIX + "/images").status_code == 401


def test_image_owner_isolation_source_download_and_revocation(studio):
    c, keys, did = studio
    login(c, keys[0])
    tid = submit(c, did)
    root = c.app.state.image_studio_service.directory(tid)
    root.mkdir(exist_ok=True)
    (root / "output.png").write_bytes(b"private png")
    with c.app.state.database.session_factory() as db:
        task = db.get(TaskRecord, tid)
        task.status = "succeeded"
        task.result_json = {"image_url": f"/api/images/{tid}/output", "seed": 42}
        db.add(
            TaskRecord(
                type="image.generate", title="private admin", status="succeeded", input_json={}
            )
        )
        db.commit()
    own = c.get(PREFIX + "/images").json()
    assert len(own) == 1 and own[0]["id"] == tid
    url = own[0]["result"]["image_url"]
    assert url == f"{PREFIX}/images/{tid}/output"
    assert c.get(url).content == b"private png"
    assert "attachment" in c.get(url + "?download=true").headers["content-disposition"]
    login(c, keys[1])
    assert c.get(PREFIX + "/images").json() == []
    for method, path in [
        ("get", url),
        ("get", f"{PREFIX}/tasks/{tid}"),
        ("delete", f"{PREFIX}/images/{tid}"),
        ("delete", f"{PREFIX}/tasks/{tid}"),
        ("post", f"{PREFIX}/tasks/{tid}/resume"),
    ]:
        assert getattr(c, method)(path).status_code == 404
    assert (
        c.post(
            PREFIX + "/images",
            json={
                "deployment_id": did,
                "prompt": "steal",
                "operation": "upscale",
                "source_task_id": tid,
            },
        ).status_code
        == 404
    )
    login(c, keys[0])
    with c.app.state.database.session_factory() as db:
        from sqlalchemy import select

        k = db.scalar(select(ApiKey).where(ApiKey.key_hash == hash_api_key(keys[0])))
        k.revoked_at = datetime.now(UTC)
        db.commit()
    assert c.get(url).status_code == 401
    assert c.get(PREFIX + "/images").status_code == 401
    assert (
        c.post(PREFIX + "/session", headers={"Authorization": "Bearer " + keys[0]}).status_code
        == 401
    )


def test_admin_cookie_never_grants_share_history(authenticated_client):
    c = authenticated_client
    assert c.get(PREFIX + "/images").status_code == 401
    c.cookies.set(COOKIE, c.cookies["dgx_session"], path=PREFIX)
    assert c.get(PREFIX + "/images").status_code == 401


def test_share_task_actions_and_global_queue_limit(studio):
    c, keys, did = studio
    login(c, keys[0])
    tid = submit(c, did)
    assert c.delete(f"{PREFIX}/tasks/{tid}").status_code == 202
    assert c.post(f"{PREFIX}/tasks/{tid}/resume").status_code == 200
    assert c.delete(f"{PREFIX}/images/{tid}").status_code == 409
    assert c.delete(f"{PREFIX}/tasks/{tid}").status_code == 202
    for _ in range(4):
        submit(c, did)
    assert c.post(f"{PREFIX}/tasks/{tid}/resume").status_code == 429
    assert (
        c.post(PREFIX + "/images", json={"deployment_id": did, "prompt": "extra"}).status_code
        == 429
    )
    assert c.delete(f"{PREFIX}/images/{tid}").status_code == 204


def test_magpie_auth_forwarded_identity_scopes_and_revocation(studio):
    c, keys, did = studio
    c.app.state.settings.magpie_enabled = True
    key = "sk-magpie-test-" + str(uuid4())
    with respx.mock as mock:
        models = mock.get("http://127.0.0.1:3425/v1/models").respond(
            200, json={"data": [{"id": "dgx-local/qwen-image"}]}
        )
        mock.get("http://127.0.0.1:3425/v1/magpie/limit").respond(200, json={"limited": False})
        login(c, key)
        assert models.calls.last.request.headers["authorization"] == "Bearer " + key
        assert models.calls.last.request.headers["x-forwarded-for"] == "192.0.2.1"
        assert c.get(PREFIX + "/models").json()[0]["id"] == did
        tid = submit(c, did)
        assert c.delete(f"{PREFIX}/tasks/{tid}").status_code == 202
        models.respond(200, json={"data": [{"id": "other-provider/qwen-image"}]})
        assert c.get(PREFIX + "/models").json() == []
        assert (
            c.post(PREFIX + "/images", json={"deployment_id": did, "prompt": "x"}).status_code
            == 403
        )
        assert c.post(f"{PREFIX}/tasks/{tid}/resume").status_code == 403
        models.respond(401)
        assert c.get(PREFIX + "/images").status_code == 401
        models.mock(side_effect=httpx.ConnectError("unavailable"))
        assert c.get(PREFIX + "/images").status_code == 503


def test_magpie_budget_cannot_be_bypassed(studio):
    c, _, _ = studio
    c.app.state.settings.magpie_enabled = True
    with respx.mock as mock:
        mock.get("http://127.0.0.1:3425/v1/models").respond(200, json={"data": []})
        mock.get("http://127.0.0.1:3425/v1/magpie/limit").respond(200, json={"limited": True})
        assert (
            c.post(
                PREFIX + "/session", headers={"Authorization": "Bearer restricted-key"}
            ).status_code
            == 403
        )
