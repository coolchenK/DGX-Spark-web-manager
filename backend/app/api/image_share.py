"""Image-only sessions backed by existing gateway keys; never admin sessions."""

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import select

from app.api.gateway import deployment_route_name
from app.api.images import (
    check_image_queue,
    output_file,
    remove_image,
    serialize_image,
    submit_image,
)
from app.dependencies import DbSession
from app.gateway.magpie import GATEWAY_URL
from app.image_schema import image_model_profile
from app.models import ApiKey, Deployment, TaskRecord
from app.security import hash_api_key

PREFIX = "/api/image-share"
COOKIE = "dgx_image_session"
router = APIRouter(prefix=PREFIX, tags=["image-share"])


@dataclass
class ImageUser:
    owner: str
    allowed_models: set[str] | None = None
    csrf: str = ""


async def validate_key(key: str, request: Request, db) -> ImageUser:
    if not key or len(key) > 512 or any(ord(c) < 33 or ord(c) > 126 for c in key):
        raise HTTPException(401, "API Key 无效或已撤销")
    saved = db.scalar(select(ApiKey).where(ApiKey.key_hash == hash_api_key(key)))
    allowed = None
    if saved:
        if saved.revoked_at is not None:
            raise HTTPException(401, "API Key 无效或已撤销")
        saved.last_used_at = datetime.now(UTC)
        db.commit()
    else:
        if not request.app.state.settings.magpie_enabled:
            raise HTTPException(401, "API Key 无效或已撤销")
        # Loopback alone bypasses Magpie authentication. Preserve its remote-key boundary.
        headers = {"Authorization": "Bearer " + key, "X-Forwarded-For": "192.0.2.1"}
        try:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                result = await client.get(GATEWAY_URL + "/v1/models", headers=headers)
                if result.status_code in {401, 403}:
                    raise HTTPException(401, "API Key 无效或已撤销")
                result.raise_for_status()
                catalog = result.json()["data"]
                allowed = {item["id"] for item in catalog}
                limit = await client.get(GATEWAY_URL + "/v1/magpie/limit", headers=headers)
                limit.raise_for_status()
                # Image jobs do not pass through Magpie's token billing. Never bypass a budget.
                if limit.json()["limited"]:
                    raise HTTPException(
                        403, "此密钥设有 Magpie 用量预算，暂不支持生图分享；请使用无用量预算的密钥"
                    )
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(503, "密钥认证服务暂不可用，请稍后重试") from exc
    owner = hmac.new(
        request.app.state.settings.secret_key.encode(),
        ("image-share:" + key).encode(),
        hashlib.sha256,
    ).hexdigest()
    return ImageUser(owner=owner, allowed_models=allowed)


async def image_user(request: Request, response: Response, db: DbSession) -> ImageUser:
    response.headers["Cache-Control"] = "private, no-store"
    token = request.cookies.get(COOKIE)
    payload = request.app.state.session_manager.load(token) if token else None
    if not payload or payload.get("role") != "image-share":
        raise HTTPException(401, "请使用 API Key 登录图片生成")
    try:
        key = request.app.state.secret_box.decrypt(payload["credential"])
    except (ValueError, KeyError):
        raise HTTPException(401, "登录已失效，请重新输入 API Key") from None
    user = await validate_key(key, request, db)
    user.csrf = payload["csrf"]
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if not request.app.state.session_manager.constant_time_equal(
            user.csrf, request.headers.get("X-CSRF-Token")
        ):
            raise HTTPException(403, "登录校验已失效，请刷新页面")
    return user


ImageAuth = Annotated[ImageUser, Depends(image_user)]


@router.post("/session")
async def login(request: Request, response: Response, db: DbSession):
    authorization = request.headers.get("Authorization", "")
    scheme, _, key = authorization.partition(" ")
    if scheme.lower() != "bearer":
        raise HTTPException(401, "请输入 API Key")
    await validate_key(key, request, db)
    csrf = secrets.token_urlsafe(32)
    token = request.app.state.session_manager.create(
        {
            "role": "image-share",
            "csrf": csrf,
            "credential": request.app.state.secret_box.encrypt(key),
        }
    )
    settings = request.app.state.settings
    response.set_cookie(
        COOKIE,
        token,
        path=PREFIX,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
        max_age=settings.session_ttl_seconds,
    )
    response.headers["Cache-Control"] = "no-store"
    return {"csrf_token": csrf}


@router.get("/session")
def session(user: ImageAuth):
    return {"csrf_token": user.csrf}


@router.delete("/session", status_code=204)
def logout(request: Request, response: Response):
    # Also allow a revoked or expired session to be cleared. Cross-site requests cannot log out.
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从图片页面退出")
    response.delete_cookie(COOKIE, path=PREFIX)
    response.headers["Cache-Control"] = "no-store"


@router.get("/models")
def models(db: DbSession, user: ImageAuth):
    rows = db.scalars(
        select(Deployment).where(
            Deployment.runtime == "viggle",
            Deployment.managed.is_(True),
            Deployment.status == "running",
        )
    )
    return [
        {
            "id": d.id,
            "name": d.name,
            "runtime": d.runtime,
            "status": d.status,
            "image_studio": image_model_profile(d.config.get("model_path", "")),
        }
        for d in rows
        if user.allowed_models is None
        or f"dgx-local/{deployment_route_name(d)}" in user.allowed_models
    ]


def owned_task(db, task_id: str, user: ImageUser) -> TaskRecord:
    task = db.get(TaskRecord, task_id)
    if (
        not task
        or task.type != "image.generate"
        or task.input_json.get("image_owner") != user.owner
    ):
        raise HTTPException(404, "图片任务不存在")
    return task


@router.get("/images")
def history(db: DbSession, user: ImageAuth):
    rows = db.scalars(
        select(TaskRecord)
        .where(
            TaskRecord.type == "image.generate",
            TaskRecord.input_json["image_owner"].as_string() == user.owner,
        )
        .order_by(TaskRecord.created_at.desc())
        .limit(50)
    )
    return [serialize_image(t, shared=True) for t in rows]


@router.post("/images", status_code=202)
async def generate(request: Request, db: DbSession, user: ImageAuth):
    return await submit_image(
        request,
        db,
        actor="image-key:" + user.owner,
        owner=user.owner,
        allowed_models=user.allowed_models,
    )


@router.get("/images/{task_id}/output")
def output(task_id: str, request: Request, db: DbSession, user: ImageAuth, download: bool = False):
    task = owned_task(db, task_id, user)
    if task.status != "succeeded":
        raise HTTPException(404, "图片尚未生成完成")
    return output_file(task, request, download)


@router.delete("/images/{task_id}", status_code=204)
def delete(task_id: str, request: Request, db: DbSession, user: ImageAuth):
    remove_image(owned_task(db, task_id, user), request, db, actor="image-key:" + user.owner)


@router.get("/tasks/{task_id}")
def task_status(task_id: str, db: DbSession, user: ImageAuth):
    return serialize_image(owned_task(db, task_id, user), shared=True)


@router.delete("/tasks/{task_id}", status_code=202)
def cancel(task_id: str, request: Request, db: DbSession, user: ImageAuth):
    task = owned_task(db, task_id, user)
    try:
        request.app.state.task_engine.request_cancel(db, task)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return serialize_image(task, shared=True)


@router.post("/tasks/{task_id}/resume")
def resume(task_id: str, request: Request, db: DbSession, user: ImageAuth):
    task = owned_task(db, task_id, user)
    deployment = db.get(Deployment, task.input_json.get("deployment_id"))
    if (
        not deployment
        or not deployment.managed
        or deployment.runtime != "viggle"
        or deployment.status != "running"
    ):
        raise HTTPException(409, "图片模型暂未运行，请联系管理员")
    if (
        user.allowed_models is not None
        and f"dgx-local/{deployment_route_name(deployment)}" not in user.allowed_models
    ):
        raise HTTPException(403, "此密钥未获准使用该图片模型")
    check_image_queue(db)
    try:
        request.app.state.task_engine.resume(db, task)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return serialize_image(task, shared=True)
