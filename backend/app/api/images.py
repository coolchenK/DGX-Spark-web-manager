import base64
import json
import shutil
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.tasks import serialize_task
from app.audit import record_audit
from app.dependencies import Admin, CsrfAdmin, DbSession
from app.image_schema import MAX_IMAGE_BYTES, MAX_REQUEST_BYTES, ImageRequest, image_model_profile
from app.models import Deployment, TaskRecord

router = APIRouter(prefix="/api/images", tags=["images"])


class CreateImageRequest(ImageRequest):
    deployment_id: str = Field(min_length=1, max_length=64)
    source_task_id: str | None = Field(default=None, max_length=64)


def serialize_image(task: TaskRecord, *, shared: bool = False) -> dict:
    result = dict(task.result_json or {})
    if shared and result.get("image_url"):
        result["image_url"] = f"/api/image-share/images/{task.id}/output"
    return {
        **serialize_task(task), "result": result,
        "request": task.input_json.get("request", {}),
        "deployment_id": task.input_json.get("deployment_id"),
        "source_task_id": task.input_json.get("source_task_id"),
    }


def check_image_queue(db: Session) -> None:
    if db.scalar(select(TaskRecord.id).where(
        TaskRecord.type == "image.generate", TaskRecord.status.in_(["queued", "running"])
    ).offset(3).limit(1)) is not None:
        raise HTTPException(429, "最多可排队 4 个生成任务，请等待当前任务完成")


@router.get("")
def list_images(db: DbSession, _: Admin) -> list[dict]:
    rows = db.scalars(select(TaskRecord).where(TaskRecord.type == "image.generate")
                      .order_by(TaskRecord.created_at.desc()).limit(50))
    return [serialize_image(task) for task in rows]


@router.post("", status_code=202)
async def create_image(request: Request, db: DbSession, admin: CsrfAdmin) -> dict:
    return await submit_image(request, db, actor=str(admin["username"]))


async def submit_image(
    request: Request, db: Session, *, actor: str,
    owner: str | None = None, allowed_models: set[str] | None = None,
) -> dict:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_REQUEST_BYTES:
            raise HTTPException(413, "最多上传 3 张参考图，每张不超过 16 MiB")
    try:
        values = json.loads(body)
        if not isinstance(values, dict):
            raise ValueError("图片请求必须是对象")
        source_id = values.get("source_task_id")
        if source_id is not None:
            if not isinstance(source_id, str) or str(UUID(source_id)) != source_id:
                raise ValueError("源图任务 ID 无效")
            if values.get("images") or values.get("operation") not in {
                "refine", "texture", "upscale",
            }:
                raise ValueError("请从历史结果选择一张源图进行放大")
            source = db.get(TaskRecord, source_id)
            if (not source or source.type != "image.generate" or source.status != "succeeded"
                    or (owner is not None and source.input_json.get("image_owner") != owner)):
                raise HTTPException(404, "源图不存在或尚未生成完成")
            path = request.app.state.image_studio_service.directory(source.id) / "output.png"
            if not path.is_file() or path.is_symlink():
                raise HTTPException(404, "源图文件不存在")
            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise HTTPException(413, "源图超过 16 MiB，请先缩小图片")
            values["images"] = [
                "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
            ]
        payload = CreateImageRequest.model_validate(values)
    except ValidationError as exc:
        # Do not reflect uploaded Base64 strings back into a validation error.
        message = "; ".join(str(item["msg"]) for item in exc.errors(include_input=False))
        raise HTTPException(422, message[:600]) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)[:200]) from exc
    deployment = db.get(Deployment, payload.deployment_id)
    if not deployment or deployment.runtime != "viggle" or not deployment.managed:
        raise HTTPException(404, "图片模型不存在")
    if allowed_models is not None:
        from app.api.gateway import deployment_route_name
        if f"dgx-local/{deployment_route_name(deployment)}" not in allowed_models:
            raise HTTPException(403, "此密钥未获准使用该图片模型")
    if deployment.status != "running":
        raise HTTPException(409, "请先启动图片模型")
    if db.scalar(select(TaskRecord.id).where(
        TaskRecord.type == "image.activate", TaskRecord.status.in_(["queued", "running"])
    ).limit(1)):
        raise HTTPException(409, "正在切换生图模型，请等待切换完成")
    model_path = deployment.config.get("model_path", "")
    if "steps" not in payload.model_fields_set:
        payload.steps = image_model_profile(model_path)["default_steps"]
    try:
        payload.validate_model(model_path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    check_image_queue(db)
    spec = ImageRequest.model_validate(
        payload.model_dump(exclude={"deployment_id", "source_task_id"})
    )
    task = request.app.state.task_engine.create_task(
        db,
        task_type="image.generate",
        title={
            "refine": "2K 精修", "texture": "4K 纹理增强",
            "upscale": "SUPIR 细节重建" if spec.sr_engine == "supir" else "Real-ESRGAN 快速超分",
        }.get(
            spec.operation, "图片编辑" if spec.images else "文生图",
        ),
        input_json={},
        commit=False,
    )
    service = request.app.state.image_studio_service
    try:
        headers = service.save_inputs(task.id, spec)
        task.input_json = {
            "deployment_id": deployment.id,
            "request": spec.model_dump(mode="json", exclude={"images"}),
            "image_headers": headers,
            "source_task_id": payload.source_task_id,
            **({"image_owner": owner} if owner is not None else {}),
        }
        record_audit(
            db,
            actor=actor,
            action="image.generate",
            resource_type="task",
            resource_id=task.id,
            details={"deployment_id": deployment.id, "reference_count": len(headers)},
        )
        db.commit()
    except Exception:
        shutil.rmtree(service.directory(task.id), ignore_errors=True)
        raise
    request.app.state.task_engine.notify()
    return serialize_image(task, shared=owner is not None)


@router.post("/models/{deployment_id}/activate", status_code=202)
def activate_image_model(deployment_id: str, request: Request, db: DbSession, admin: CsrfAdmin):
    deployment = db.get(Deployment, deployment_id)
    if not deployment or deployment.runtime != "viggle" or not deployment.managed:
        raise HTTPException(404, "图片模型不存在")
    if db.scalar(select(TaskRecord.id).where(
        TaskRecord.type == "image.generate", TaskRecord.status.in_(["queued", "running"])
    ).limit(1)):
        raise HTTPException(409, "请等待或取消当前生成任务后再切换模型")
    task = request.app.state.task_engine.create_task(
        db, task_type="image.activate", title=f"切换生图模型：{deployment.name}",
        input_json={"deployment_id": deployment_id},
        idempotency_key=f"image:activate:{deployment_id}", commit=False,
    )
    record_audit(db, actor=str(admin["username"]), action="image.activate",
                 resource_type="deployment", resource_id=deployment_id)
    db.commit()
    request.app.state.task_engine.notify()
    return serialize_task(task)


@router.get("/{task_id}/output")
def image_output(task_id: str, request: Request, db: DbSession, _: Admin, download: bool = False):
    task = db.get(TaskRecord, task_id)
    if not task or task.type != "image.generate" or task.status != "succeeded":
        raise HTTPException(404, "图片不存在")
    return output_file(task, request, download)


def output_file(task: TaskRecord, request: Request, download: bool = False):
    path = request.app.state.image_studio_service.directory(task.id) / "output.png"
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "图片文件不存在")
    return FileResponse(
        path,
        media_type="image/png",
        filename=f"image-{task.id}.png" if download else None,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.delete("/{task_id}", status_code=204)
def delete_image(task_id: str, request: Request, db: DbSession, admin: CsrfAdmin):
    task = db.get(TaskRecord, task_id)
    if not task or task.type != "image.generate":
        raise HTTPException(404, "图片任务不存在")
    remove_image(task, request, db, actor=str(admin["username"]))


def remove_image(task: TaskRecord, request: Request, db: Session, *, actor: str):
    if task.status in {"running", "queued"}:
        raise HTTPException(409, "请先取消生成任务")
    shutil.rmtree(request.app.state.image_studio_service.directory(task.id), ignore_errors=True)
    record_audit(
        db,
        actor=actor,
        action="image.delete",
        resource_type="task",
        resource_id=task.id,
    )
    db.delete(task)
    db.commit()
