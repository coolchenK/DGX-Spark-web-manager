"""Authenticated panel API around a private, pinned ComfyUI worker."""

import argparse
import asyncio
import base64
import hmac
import io
import json
import logging
import math
import os
import secrets
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from PIL import Image, ImageOps

from image_schema import ImageRequest, MAX_REQUEST_BYTES, QWEN_TURBO_FILES, decode_reference
from workflow import build_workflow

LOG = logging.getLogger("qwen-image-turbo")
COMFY = "http://127.0.0.1:8188"
ROOT = Path("/tmp/qwen-image-panel")
Image.MAX_IMAGE_PIXELS = 20_000_000


def prepare_request(values, model_path):
    spec = ImageRequest.model_validate(values)
    spec.validate_model(model_path)
    references = []
    for value in spec.images:
        with Image.open(io.BytesIO(decode_reference(value))) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"} or image.width * image.height > 20_000_000:
                raise ValueError("参考图格式不支持或超过 2000 万像素")
            references.append(ImageOps.exif_transpose(image).convert("RGBA"))
    width, height = spec.dimensions(references[0].size if references else None)
    for i, image in enumerate(references):
        # The first reference latent must match output geometry in Qwen Image 2.1.
        if i == 0:
            references[i] = ImageOps.pad(image, (width, height), method=Image.Resampling.LANCZOS,
                                        color=(255, 255, 255, 255))
        else:
            ratio = min(16 / 9, max(9 / 16, image.width / image.height))
            size = (max(32, round(spec.resolution * math.sqrt(ratio) / 32) * 32),
                    max(32, round(spec.resolution / math.sqrt(ratio) / 32) * 32))
            references[i] = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS,
                                        color=(255, 255, 255, 255))
    return spec, width, height, references


def process_rss_gib(pid):
    if not pid:
        return 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return 0.0


async def check_memory(client, model_path, width, height, references, comfy_pid=None):
    vram_resident = 0.0
    if client is not None and comfy_pid:
        stats = (await client.get(COMFY + "/system_stats")).json()
        vram_resident = sum(max(0, d["torch_vram_total"] - d["torch_vram_free"])
                            for d in stats.get("devices", [])) / 1024**3
    # ComfyUI keeps ~1 GiB baseline RSS when idle; RSS above that reflects CPU-offloaded weights.
    cpu_resident = max(0.0, process_rss_gib(comfy_pid) - 1.0)
    weights = sum((Path(model_path) / name).stat().st_size for name in QWEN_TURBO_FILES) / 1024**3
    resident = min(weights, vram_resident + cpu_resident)
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(fields["MemAvailable"].split()[0]) / 1024**2
    reserve = float(os.environ.get("IMAGE_MEMORY_RESERVE_GIB", "1"))
    required = max(0, weights - resident) + 2 + 3 * width * height / 1024**2 * (1 + 0.5 * references) + reserve
    if available < required:
        raise ValueError(f"内存不足，已拒绝启动生成：当前可用 {available:.1f} GiB，"
                         f"{width}×{height}、{references} 张参考图需至少 {required:.1f} GiB"
                         f"（含 {reserve:g} GiB 系统余量）。请降低分辨率或停止其他模型。")


def create_app(model_path, model_name, token):
    if not token:
        raise ValueError("IMAGE_API_KEY is required")
    gate = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        for name in ("input", "output", "temp", "user"):
            (ROOT / name).mkdir(parents=True, exist_ok=True)
        for name, folder in zip(QWEN_TURBO_FILES, ("diffusion_models", "text_encoders", "vae")):
            source = Path(model_path) / name
            if not source.is_file():
                raise ValueError(f"缺少模型文件：{name}")
            target = Path("/opt/ComfyUI/models") / folder / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(source)
        process = subprocess.Popen([
            sys.executable, "/opt/ComfyUI/main.py", "--listen", "127.0.0.1", "--port", "8188",
            "--disable-all-custom-nodes", "--offline", "--disable-dynamic-vram",
            "--disable-async-offload", "--disable-pinned-memory", "--reserve-vram", "1",
            "--use-pytorch-cross-attention", "--cache-classic", "--disable-metadata",
            "--input-directory", str(ROOT / "input"), "--output-directory", str(ROOT / "output"),
            "--temp-directory", str(ROOT / "temp"), "--user-directory", str(ROOT / "user"),
        ], cwd="/opt/ComfyUI")
        app.state.process = process
        app.state.cleanups = set()
        try:
            async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                for _ in range(180):
                    if process.poll() is not None:
                        raise RuntimeError("ComfyUI 初始化失败，请检查部署日志")
                    try:
                        response = await client.get(COMFY + "/object_info/TextEncodeQwenImage21")
                        if response.is_success and "TextEncodeQwenImage21" in response.json():
                            break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1)
                else:
                    raise RuntimeError("ComfyUI 启动超时")
            yield
        finally:
            process.terminate()
            try:
                await asyncio.to_thread(process.wait, timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                await asyncio.to_thread(process.wait)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        if app.state.process.poll() is not None:
            raise HTTPException(503, "ComfyUI worker exited")
        return {"status": "ok", "model": model_name, "busy": gate.locked(), "quantization": "NVFP4"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "local",
                "capabilities": ["image_generation", "image_editing"], "input_modalities": ["text", "image"]}]}

    @app.post("/generate")
    async def generate(request: Request):
        if not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
            raise HTTPException(401, "Unauthorized")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "请求超过 65 MiB")
        try:
            spec, width, height, references = prepare_request(json.loads(body), model_path)
        except Exception as exc:
            if hasattr(exc, "errors"):
                detail = "; ".join(e["msg"] for e in exc.errors(include_input=False))
            else:
                detail = str(exc)
            raise HTTPException(422, detail[:500]) from exc
        if gate.locked():
            raise HTTPException(409, "当前已有生图任务，请稍后重试")
        await gate.acquire()
        job = str(uuid4())
        seed = spec.seed if spec.seed is not None else secrets.randbelow(2**32)

        async def cleanup():
            try:
                async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
                    await client.post(COMFY + "/queue", json={"delete": [job]})
                    await client.post(COMFY + "/interrupt", json={"prompt_id": job})
                    for _ in range(120):
                        queue = (await client.get(COMFY + "/queue")).json()
                        if not any(item[1] == job for item in queue.get("queue_running", [])):
                            break
                        await asyncio.sleep(0.5)
                    else:
                        app.state.process.terminate()
                    await client.post(COMFY + "/history", json={"delete": [job]})
            except Exception:
                LOG.exception("ComfyUI task cleanup failed")
            finally:
                for folder in ("input", "output"):
                    for path in (ROOT / folder).glob(job + "*"):
                        path.unlink(missing_ok=True)
                gate.release()

        async def stream():
            import aiohttp
            started = time.monotonic()
            try:
                async with httpx.AsyncClient(timeout=30, trust_env=False) as client, aiohttp.ClientSession() as socket_client:
                    await check_memory(client, model_path, width, height, len(references), comfy_pid=app.state.process.pid)
                    files = []
                    for i, image in enumerate(references):
                        filename = f"{job}-ref{i}.png"
                        image.save(ROOT / "input" / filename)
                        files.append(filename)
                    graph = build_workflow(spec.prompt, width, height, seed, files, job)
                    socket = await socket_client.ws_connect(COMFY + "/ws?clientId=" + job)
                    response = await client.post(COMFY + "/prompt", json={"prompt": graph, "prompt_id": job, "client_id": job})
                    if not response.is_success:
                        LOG.error("Workflow rejected: %s", response.text[:4000])
                        raise ValueError("生图工作流校验失败，请检查部署日志")
                    yield json.dumps({"type": "progress", "progress": 10,
                                      "message": "加载模型并编码参考图与提示词，随后执行官方 8 步采样"}) + "\n"
                    while time.monotonic() - started < 1500:
                        response = await client.get(COMFY + "/history/" + job)
                        response.raise_for_status()
                        history = response.json().get(job)
                        if history:
                            if history.get("status", {}).get("status_str") == "error":
                                errors = [x[1].get("exception_message", "生成失败") for x in history["status"]["messages"]
                                          if x[0] == "execution_error"]
                                raise ValueError("; ".join(errors)[:500] or "生成被中断")
                            outputs = history.get("outputs", {}).get("output", {}).get("images", [])
                            if outputs:
                                data = outputs[0]
                                path = (ROOT / "output" / data.get("subfolder", "") / data["filename"]).resolve()
                                if not path.is_relative_to((ROOT / "output").resolve()):
                                    raise ValueError("无效的输出路径")
                                raw = path.read_bytes()
                                with Image.open(io.BytesIO(raw)) as result:
                                    if result.size != (width, height):
                                        raise ValueError(f"输出尺寸不符：{result.size}，预期 {(width, height)}")
                                yield json.dumps({"type": "result", "image": base64.b64encode(raw).decode(),
                                                  "seed": seed, "width": width, "height": height, "steps": 8,
                                                  "seconds": round(time.monotonic() - started, 2)}) + "\n"
                                return
                        try:
                            event = await socket.receive(timeout=1)
                            message = event.json() if event.type == aiohttp.WSMsgType.TEXT else {}
                            data = message.get("data", {})
                            if message.get("type") == "progress" and data.get("prompt_id") == job and data.get("node") == "sample":
                                value, total = data.get("value", 0), max(1, data.get("max", 8))
                                yield json.dumps({"type": "progress", "progress": 20 + 65 * value / total,
                                                  "message": f"Qwen Image Turbo 采样 {value}/{total}"}) + "\n"
                            elif message.get("type") == "executing" and data.get("node") == "decode":
                                yield json.dumps({"type": "progress", "progress": 90, "message": "解码并保存图片"}) + "\n"
                            else:
                                yield "{\"type\":\"heartbeat\"}\n"
                        except TimeoutError:
                            yield "{\"type\":\"heartbeat\"}\n"
                    raise TimeoutError("生成超时")
            except Exception as exc:
                LOG.exception("Qwen Image generation failed")
                yield json.dumps({"type": "error", "message": str(exc)[:500]}) + "\n"
            finally:
                task = asyncio.create_task(cleanup())
                app.state.cleanups.add(task)
                task.add_done_callback(app.state.cleanups.discard)
                await asyncio.shield(task)

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    return app


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.model_path, args.served_model_name, os.environ.get("IMAGE_API_KEY", "")),
                host="0.0.0.0", port=args.port)
