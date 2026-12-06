import base64
import json
import shutil
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.audit import record_audit
from app.dependencies import Admin, get_db
from app.gateway.adapters import adapter_for_runtime
from app.gateway.proxy import (
    GENERATION_KEYS,
    UsageScanner,
    extract_usage_from_json,
    merge_generation_defaults,
    openai_error,
    proxy_openai_request,
    record_request_metric,
    upstream_inference_timeout,
)
from app.gateway.responses import (
    RESPONSES_ENDPOINT,
    ResponsesTranslationError,
    ResponsesTurnTranslator,
    responses_to_chat_request,
    uses_thinking_toggle,
)
from app.gateway.responses_stream import (
    ResponsesStreamTranslator,
    parse_chat_sse_frames,
)
from app.models import ApiKey, Deployment, RequestMetric, TaskRecord
from app.runtime.base import QWEN_FIXED_CHAT_TEMPLATE_PROFILE, GenerationDefaults
from app.security import hash_api_key
from app.services.model_capabilities import (
    input_modalities,
    runtime_multimodal_parameters,
)
from app.services.upstream_gateway import (
    UpstreamGatewayConfig,
    UpstreamModelCache,
    bounded_probe_detail,
    fetch_upstream_models,
    resolve_upstream_gateway,
    upstream_model_entry,
    upstream_request_url,
)

router = APIRouter(tags=["openai-gateway"])
GatewayDb = Annotated[Session, Depends(get_db)]
_route_positions: dict[str, int] = defaultdict(int)
_route_lock = Lock()
RUNTIME_CAPACITY_PROBE_TIMEOUT_SECONDS = 1.0


class GatewayAuthError(Exception):
    pass


class GatewayActivity:
    def __init__(self) -> None:
        self._current = 0
        self._lock = Lock()

    @property
    def current(self) -> int:
        with self._lock:
            return self._current

    def start(self) -> None:
        with self._lock:
            self._current += 1

    def finish(self) -> None:
        with self._lock:
            self._current = max(0, self._current - 1)


def require_gateway_key(
    request: Request,
    db: GatewayDb,
    authorization: Annotated[str | None, Header()] = None,
) -> ApiKey | None:
    if getattr(request.state, "magpie_local_only", False):
        return None
    if not authorization or not authorization.startswith("Bearer "):
        raise_gateway_auth()
    value = authorization.removeprefix("Bearer ").strip()
    api_key = db.scalar(
        select(ApiKey).where(
            ApiKey.key_hash == hash_api_key(value),
            ApiKey.revoked_at.is_(None),
        )
    )
    if not api_key:
        raise_gateway_auth()
    api_key.last_used_at = datetime.now(UTC)
    db.commit()
    return api_key


def raise_gateway_auth() -> None:
    raise GatewayAuthError()


GatewayKey = Annotated[ApiKey, Depends(require_gateway_key)]


def deployment_route_name(deployment: Deployment) -> str:
    configured = (deployment.config or {}).get("route_alias")
    return str(configured or deployment.api_model_name)


def select_routed_deployment(
    db: Session,
    model: str,
    required_capability: str | set[str] | tuple[str, ...] | None = None,
    *,
    runtime: str | None = None,
) -> Deployment | None:
    required = (
        {required_capability}
        if isinstance(required_capability, str)
        else set(required_capability or ())
    )
    deployments = list(
        db.scalars(
            select(Deployment)
            .where(
                Deployment.status == "running",
                Deployment.health == "healthy",
            )
            .order_by(Deployment.created_at, Deployment.id)
        )
    )
    candidates = [
        deployment
        for deployment in deployments
        if deployment_route_name(deployment) == model
        and required.issubset(set(deployment.capabilities))
        and (runtime is None or deployment.runtime == runtime)
    ]
    if not candidates:
        return None
    with _route_lock:
        route_key = "\0".join((model, runtime or "", *sorted(required)))
        position = _route_positions[route_key]
        _route_positions[route_key] = position + 1
    return candidates[position % len(candidates)]


class MultimodalRequestError(ValueError):
    pass


def _normalize_media_part(
    part: Mapping[str, Any],
    *,
    target_type: str,
    field: str,
) -> dict[str, Any]:
    normalized = dict(part)
    value = normalized.get(field)
    if isinstance(value, str):
        media = {"url": value}
    elif isinstance(value, Mapping):
        media = dict(value)
    else:
        if normalized.get("file_id"):
            raise MultimodalRequestError(
                "file_id media inputs are not available on this gateway; use a URL or data URL"
            )
        raise MultimodalRequestError(f"{field} must be a URL string or an object containing url")
    if not isinstance(media.get("url"), str) or not str(media["url"]).strip():
        raise MultimodalRequestError(f"{field}.url must be a non-empty string")
    if target_type == "image_url" and "detail" in normalized and "detail" not in media:
        media["detail"] = normalized.pop("detail")
    normalized.pop("file_id", None)
    normalized["type"] = target_type
    normalized[field] = media
    return normalized


def normalize_multimodal_chat_body(body: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    normalized = dict(body)
    messages = normalized.get("messages")
    if not isinstance(messages, list):
        return normalized, set()

    requested: set[str] = set()
    output_messages: list[Any] = []
    for message in messages:
        if not isinstance(message, Mapping):
            output_messages.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            output_messages.append(message)
            continue
        output_parts: list[Any] = []
        for part in content:
            if not isinstance(part, Mapping):
                output_parts.append(part)
                continue
            part_type = str(part.get("type") or "").casefold().replace("-", "_")
            if not part_type:
                if "image_url" in part:
                    part_type = "image_url"
                elif "video_url" in part:
                    part_type = "video_url"
            if part_type == "input_text":
                rewritten = dict(part)
                rewritten["type"] = "text"
                output_parts.append(rewritten)
            elif part_type in {"image_url", "input_image"}:
                requested.add("image")
                output_parts.append(
                    _normalize_media_part(part, target_type="image_url", field="image_url")
                )
            elif part_type in {"video_url", "input_video"}:
                requested.add("video")
                output_parts.append(
                    _normalize_media_part(part, target_type="video_url", field="video_url")
                )
            else:
                output_parts.append(part)
        rewritten_message = dict(message)
        rewritten_message["content"] = output_parts
        output_messages.append(rewritten_message)
    normalized["messages"] = output_messages
    return normalized, requested


def requested_multimodal_runtime(body: Mapping[str, Any]) -> str | None:
    vllm = {"mm_processor_kwargs", "media_io_kwargs"}.intersection(body)
    sglang = {"images_config", "use_audio_in_video"}.intersection(body)
    if vllm and sglang:
        raise MultimodalRequestError(
            "vLLM and SGLang multimodal request parameters cannot be mixed"
        )
    for key in ("mm_processor_kwargs", "media_io_kwargs", "images_config"):
        if key in body and body[key] is not None and not isinstance(body[key], Mapping):
            raise MultimodalRequestError(f"{key} must be an object")
    if "use_audio_in_video" in body and not isinstance(body["use_audio_in_video"], bool):
        raise MultimodalRequestError("use_audio_in_video must be a boolean")
    if vllm:
        return "vllm"
    if sglang:
        return "sglang"
    return None


_QWEN4_NATIVE_EFFORT_ALIASES = {
    "none": "off",
    "off": "off",
    "false": "off",
    "disabled": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "ultra": "xhigh",
    "ultracode": "xhigh",
    "extreme": "xhigh",
}

_QWEN4_NON_THINKING_DEFAULTS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "presence_penalty": 1.5,
}


def _is_qwen4_native_deployment(deployment: Deployment) -> bool:
    config = deployment.config if isinstance(deployment.config, Mapping) else {}
    spec = config.get("spec") if isinstance(config.get("spec"), Mapping) else {}
    compatibility = config.get("compatibility")
    architectures = (
        compatibility.get("architectures", []) if isinstance(compatibility, Mapping) else []
    )
    return (
        spec.get("chat_template") in {None, "model"}
        and isinstance(architectures, list)
        and "Qwen4MoeForConditionalGeneration" in architectures
    )


def _is_qwen4_thinking_disabled(body: Mapping[str, Any]) -> bool:
    effort = body.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip().lower() in {"off", "none", "false", "disabled"}:
        return True
    tk = body.get("chat_template_kwargs")
    if isinstance(tk, Mapping):
        if tk.get("enable_thinking") is False:
            return True
        tk_eff = tk.get("reasoning_effort")
        if isinstance(tk_eff, str) and tk_eff.strip().lower() in {
            "off", "none", "false", "disabled",
        }:
            return True
    thinking = body.get("thinking")
    if (
        isinstance(thinking, Mapping)
        and str(thinking.get("type") or "").strip().lower() == "disabled"
    ):
        return True
    return False


def deployment_reasoning_levels(deployment: Deployment) -> tuple[str, ...]:
    if _is_qwen4_native_deployment(deployment):
        return ("low", "high", "xhigh")
    config = deployment.config if isinstance(deployment.config, Mapping) else {}
    spec = config.get("spec") if isinstance(config.get("spec"), Mapping) else {}
    compatibility = config.get("compatibility")
    architectures = (
        compatibility.get("architectures", []) if isinstance(compatibility, Mapping) else []
    )
    # The native Flash Next template has graded effort despite its thinking toggle.
    if spec.get("chat_template") == QWEN_FIXED_CHAT_TEMPLATE_PROFILE or (
        spec.get("chat_template") == "model"
        and isinstance(architectures, list)
        and "Qwen4ExpForConditionalGeneration" in architectures
    ):
        return ("low", "medium", "xhigh")
    return ()


def normalize_reasoning_effort(
    body: dict[str, Any],
    *,
    deployment: Deployment,
) -> dict[str, Any]:
    """Translate standard reasoning_effort to model-compatible template fields."""
    normalized = dict(body)
    if _is_qwen4_native_deployment(deployment):
        effort = normalized.get("reasoning_effort")
        template_kwargs = normalized.get("chat_template_kwargs")
        template_kwargs = dict(template_kwargs) if isinstance(template_kwargs, Mapping) else {}
        if isinstance(effort, str):
            canonical = effort.strip().lower()
            mapped = _QWEN4_NATIVE_EFFORT_ALIASES.get(canonical, canonical)
            normalized["reasoning_effort"] = mapped
            if "reasoning_effort" in template_kwargs:
                template_kwargs["reasoning_effort"] = mapped
            if mapped == "off":
                template_kwargs.pop("enable_thinking", None)
        elif isinstance(template_kwargs.get("reasoning_effort"), str):
            canonical = template_kwargs["reasoning_effort"].strip().lower()
            mapped = _QWEN4_NATIVE_EFFORT_ALIASES.get(canonical, canonical)
            template_kwargs["reasoning_effort"] = mapped
            if mapped == "off":
                template_kwargs.pop("enable_thinking", None)
        if template_kwargs:
            normalized["chat_template_kwargs"] = template_kwargs
        elif "chat_template_kwargs" in normalized and not template_kwargs:
            normalized.pop("chat_template_kwargs", None)
        return normalized

    aliases = (
        {
            "high": "xhigh",
            "max": "xhigh",
            "ultracode": "xhigh",
            "extreme": "xhigh",
            "minimal": "low",
            "off": "none",
        }
        if deployment_reasoning_levels(deployment)
        else {"high": "medium"}
    )

    effort = normalized.get("reasoning_effort")
    if isinstance(effort, str):
        canonical_effort = effort.strip().lower()
        normalized["reasoning_effort"] = aliases.get(canonical_effort, canonical_effort)

    template_kwargs = normalized.get("chat_template_kwargs")
    template_kwargs = dict(template_kwargs) if isinstance(template_kwargs, Mapping) else {}
    if isinstance(effort, str):
        template_kwargs["reasoning_effort"] = normalized["reasoning_effort"]
        if normalized["reasoning_effort"] == "none":
            template_kwargs["enable_thinking"] = False
    elif isinstance(template_kwargs.get("reasoning_effort"), str):
        canonical_effort = template_kwargs["reasoning_effort"].strip().lower()
        template_kwargs["reasoning_effort"] = aliases.get(canonical_effort, canonical_effort)
    if template_kwargs:
        normalized["chat_template_kwargs"] = template_kwargs
    return normalized


def deployment_generation_settings(
    deployment: Deployment,
) -> tuple[dict[str, Any], set[str]]:
    config = deployment.config
    if not isinstance(config, Mapping):
        return {}, set()
    spec = config.get("spec")
    capability_snapshot = config.get("runtime_capabilities")
    if not isinstance(spec, Mapping) or not isinstance(capability_snapshot, Mapping):
        return {}, set()
    defaults = spec.get("generation_defaults")
    supported = capability_snapshot.get("generation_defaults")
    if not isinstance(defaults, Mapping) or not isinstance(supported, list):
        return {}, set()
    validated: dict[str, Any] = {}
    for key in GENERATION_KEYS:
        if key not in defaults:
            continue
        try:
            parsed = GenerationDefaults.model_validate(
                {key: defaults[key]}, strict=True
            ).model_dump(mode="json", exclude_none=True)
        except (TypeError, ValueError):
            continue
        if key in parsed:
            validated[key] = parsed[key]
    return validated, {key for key in supported if isinstance(key, str)}


def deployment_context_limits(deployment: Deployment) -> dict[str, int | None]:
    """Resolve public limits from configured context and live runtime capacity."""
    config = deployment.config if isinstance(deployment.config, Mapping) else {}
    spec = config.get("spec") if isinstance(config.get("spec"), Mapping) else {}
    configured_context = spec.get("context_length") or config.get("context_length")
    if not isinstance(configured_context, int) or isinstance(configured_context, bool):
        configured_context = None

    runtime_capacity: int | None = None
    if deployment.runtime == "sglang":
        try:
            with httpx.Client(
                timeout=RUNTIME_CAPACITY_PROBE_TIMEOUT_SECONDS,
                trust_env=False,
            ) as client:
                payload = None
                for info_path in ("/server_info", "/get_server_info"):
                    try:
                        response = client.get(
                            f"{deployment.endpoint_url.rstrip('/')}{info_path}"
                        )
                        response.raise_for_status()
                        payload = response.json()
                        break
                    except (httpx.HTTPError, ValueError):
                        continue
        except (httpx.HTTPError, ValueError):
            payload = None
        if isinstance(payload, Mapping):
            candidate = payload.get("max_total_num_tokens")
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > 0:
                runtime_capacity = candidate

    if configured_context is None:
        context_length = runtime_capacity
    elif runtime_capacity is None:
        context_length = configured_context
    else:
        context_length = min(configured_context, runtime_capacity)

    defaults = (
        dict(spec.get("generation_defaults") or {})
        if isinstance(spec.get("generation_defaults"), Mapping)
        else {}
    )
    max_output_tokens = defaults.get("max_tokens")
    if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool):
        max_output_tokens = None
    if deployment.runtime in {"laya", "viggle"}:
        max_output_tokens = 0
    if deployment.runtime == "viggle":
        context_length = configured_context = runtime_capacity = None
    max_input_tokens = (
        max(context_length - max_output_tokens, 0)
        if context_length is not None and max_output_tokens is not None
        else context_length
    )
    return {
        "context_length": context_length,
        "configured_context_length": configured_context,
        "runtime_token_capacity": runtime_capacity,
        "max_input_tokens": max_input_tokens,
        "max_output_tokens": max_output_tokens,
    }


def _healthy_gateway_deployments(db: Session) -> list[Deployment]:
    return list(
        db.scalars(
            select(Deployment).where(
                Deployment.status == "running",
                Deployment.health == "healthy",
            )
        )
    )


def _model_catalog_entry(
    deployment: Deployment,
    *,
    capability_names: list[str] | None = None,
    context_limits: Mapping[str, int | None] | None = None,
) -> dict[str, Any]:
    route_name = deployment_route_name(deployment)
    limits = dict(context_limits or deployment_context_limits(deployment))
    context_length = limits.get("context_length")
    configured_context_length = limits.get("configured_context_length")
    runtime_token_capacity = limits.get("runtime_token_capacity")
    max_output_tokens = limits.get("max_output_tokens")
    max_input_tokens = limits.get("max_input_tokens")
    capability_set = set(
        deployment.capabilities if capability_names is None else capability_names
    )
    text_generation = bool(capability_set.intersection({"chat", "completion"}))
    decision = "decision" in capability_set
    image_generation = "image_generation" in capability_set
    vision = "image" in capability_set
    video = "video" in capability_set
    modalities = input_modalities(capability_set)
    multimodal_parameters = (
        runtime_multimodal_parameters(deployment.runtime) if vision or video else []
    )
    return {
        "id": route_name,
        # `name` carries the human-readable label while `id` stays the API
        # routing identity referenced by clients.
        "name": deployment.name,
        "display_name": deployment.name,
        "description": f"{deployment.name} via DGX Spark Web Manager",
        **(
            {"context_windows": {"english": 512, "multilingual": 1024, "typed-decisions": 1024}}
            if decision
            else {}
        ),
        "apiFormat": "dgx-image-studio"
        if image_generation
        else ("laya-decisions" if decision else "openai-chat"),
        "api_format": "dgx-image-studio"
        if image_generation
        else ("laya-decisions" if decision else "openai-chat"),
        "api": "/api/images (panel session)"
        if image_generation
        else ("laya /v1/decisions" if decision else "openai-compatible chat/completions"),
        "context_length": context_length,
        "contextWindow": context_length,
        "configured_context_length": configured_context_length,
        "runtime_token_capacity": runtime_token_capacity,
        "max_output_tokens": max_output_tokens,
        "maxOutputTokens": max_output_tokens,
        "limit": {
            "context": context_length,
            "input": max_input_tokens,
            "output": max_output_tokens,
        },
        "modalities": {
            "input": modalities,
            "output": (
                ["image"]
                if image_generation
                else ["json"]
                if decision
                else ["text", "image"]
                if "image_generation" in capability_set
                else ["text"]
            ),
        },
        "input_modalities": modalities,
        "multimodal_parameters": multimodal_parameters,
        "multimodal": {
            "image_content_type": "image_url" if vision else None,
            "video_content_type": "video_url" if video else None,
            "request_parameters": multimodal_parameters,
        },
        "attachment": vision or video,
        "tool_call": text_generation,
        "toolCall": text_generation,
        "structured_output": text_generation or decision,
        "reasoning": text_generation,
        "capabilities": {
            **({"decision": True} if decision else {}),
            "vision": vision,
            "video": video,
            "functionCalling": text_generation,
            "reasoning": text_generation,
            "streaming": text_generation,
            "contextWindow": context_length,
            "maxOutputTokens": max_output_tokens,
            "tokensPerSecond": deployment.benchmark_tps,
        },
        "performance": {
            "status": deployment.benchmark_status or "unavailable",
            "tokens_per_second": deployment.benchmark_tps,
            "completion_tokens": deployment.benchmark_completion_tokens,
            "duration_seconds": deployment.benchmark_duration_seconds,
            "tested_at": (
                deployment.benchmark_tested_at.isoformat()
                if deployment.benchmark_tested_at is not None
                else None
            ),
        },
    }




@router.get("/v1/models")
async def openai_models(
    request: Request, _: GatewayKey, db: GatewayDb
) -> dict[str, Any]:
    deployments = _healthy_gateway_deployments(db)
    context_limits = {
        deployment.id: deployment_context_limits(deployment) for deployment in deployments
    }
    routes: dict[str, dict[str, Any]] = {}
    for deployment in deployments:
        route_name = deployment_route_name(deployment)
        deployment_limits = context_limits[deployment.id]
        if route_name not in routes:
            config = deployment.config if isinstance(deployment.config, Mapping) else {}
            spec = config.get("spec") if isinstance(config.get("spec"), Mapping) else {}
            context_length = deployment_limits["context_length"]
            configured_context_length = deployment_limits["configured_context_length"]
            runtime_token_capacity = deployment_limits["runtime_token_capacity"]
            generation_defaults = (
                dict(spec.get("generation_defaults") or {})
                if isinstance(spec.get("generation_defaults"), Mapping)
                else {}
            )
            max_output_tokens = deployment_limits["max_output_tokens"]
            max_input_tokens = deployment_limits["max_input_tokens"]
            max_concurrency = spec.get("max_concurrency")
            benchmark_tps = deployment.benchmark_tps
            benchmark_status = deployment.benchmark_status or (
                "succeeded" if benchmark_tps is not None else "unavailable"
            )
            performance = {
                "status": benchmark_status,
                "tokens_per_second": benchmark_tps,
                "completion_tokens": deployment.benchmark_completion_tokens,
                "duration_seconds": deployment.benchmark_duration_seconds,
                "tested_at": (
                    deployment.benchmark_tested_at.isoformat()
                    if deployment.benchmark_tested_at is not None
                    else None
                ),
            }
            limits = {
                "context_window": context_length,
                "configured_context_length": configured_context_length,
                "runtime_token_capacity": runtime_token_capacity,
                "max_input_tokens": max_input_tokens,
                "max_output_tokens": max_output_tokens,
                "max_concurrency": max_concurrency,
            }
            metadata = {
                **limits,
                "context_length": context_length,
                "configured_context_length": configured_context_length,
                "runtime_token_capacity": runtime_token_capacity,
                "max_model_len": context_length,
                "max_context_tokens": context_length,
                "output_token_limit": max_output_tokens,
                "tokens_per_second": benchmark_tps,
                "benchmark_tps": benchmark_tps,
                "runtime": deployment.runtime,
                "capabilities": list(deployment.capabilities),
                "input_modalities": input_modalities(deployment.capabilities),
                "multimodal_parameters": (
                    runtime_multimodal_parameters(deployment.runtime)
                    if set(deployment.capabilities).intersection({"image", "video"})
                    else []
                ),
            }
            routes[route_name] = {
                "id": route_name,
                "object": "model",
                "created": int(deployment.created_at.timestamp()),
                "owned_by": "dgx-spark-manager",
                "root": route_name,
                "capabilities": list(deployment.capabilities),
                "instances": 1,
                "runtime": deployment.runtime,
                "endpoint_url": deployment.endpoint_url,
                # OpenAI-compatible model objects allow provider extensions. Keep
                # several established aliases so discovery clients with different
                # schemas can recognize the same limits without guesswork.
                "context_length": context_length,
                "configured_context_length": configured_context_length,
                "runtime_token_capacity": runtime_token_capacity,
                "max_model_len": context_length,
                "max_context_tokens": context_length,
                "context_window": context_length,
                "max_input_tokens": max_input_tokens,
                "max_output_tokens": max_output_tokens,
                "max_tokens": max_output_tokens,
                "output_token_limit": max_output_tokens,
                "max_concurrency": max_concurrency,
                "generation_defaults": generation_defaults,
                "benchmark_tps": benchmark_tps,
                "tokens_per_second": benchmark_tps,
                "performance": performance,
                "limits": limits,
                "metadata": metadata,
            }
            continue
        route = routes[route_name]
        route["created"] = min(route["created"], int(deployment.created_at.timestamp()))
        route["capabilities"] = [
            capability
            for capability in route["capabilities"]
            if capability in deployment.capabilities
        ]
        route["instances"] += 1
        member_context = deployment_limits["context_length"]
        if isinstance(member_context, int) and (
            not isinstance(route["context_length"], int)
            or member_context < route["context_length"]
        ):
            route["context_length"] = member_context
            route["context_window"] = member_context
            route["max_model_len"] = member_context
            route["max_context_tokens"] = member_context
            max_output_tokens = route.get("max_output_tokens")
            route["max_input_tokens"] = (
                max(member_context - max_output_tokens, 0)
                if isinstance(max_output_tokens, int)
                else member_context
            )
    # Keep the standard OpenAI list envelope while enriching each item with
    # discovery metadata so OpenAI-compatible clients can read context
    # limits and modalities without extra round trips.
    for route in routes.values():
        members = [
            candidate
            for candidate in deployments
            if deployment_route_name(candidate) == route["id"]
        ]
        deployment = members[0]
        capability_names = list(route["capabilities"])
        route.update(
            _model_catalog_entry(
                deployment,
                capability_names=capability_names,
                context_limits={
                    "context_length": route["context_length"],
                    "configured_context_length": route["configured_context_length"],
                    "runtime_token_capacity": route["runtime_token_capacity"],
                    "max_input_tokens": route["max_input_tokens"],
                    "max_output_tokens": route["max_output_tokens"],
                },
            )
        )
        route["object"] = "model"
        route["created"] = route.get("created", int(deployment.created_at.timestamp()))
        route["owned_by"] = "dgx-spark-manager"
        route["root"] = route["id"]
        route["instances"] = route.get("instances", 1)
        route["runtime"] = deployment.runtime
        route["endpoint_url"] = deployment.endpoint_url
        route["generation_defaults"] = (
            (deployment.config.get("spec") or {}).get("generation_defaults") or {}
            if isinstance(deployment.config, Mapping)
            else {}
        )
        route["benchmark_tps"] = deployment.benchmark_tps
        route["tokens_per_second"] = deployment.benchmark_tps
        route["metadata"] = {
            "context_window": route["context_window"],
            "configured_context_length": route["configured_context_length"],
            "runtime_token_capacity": route["runtime_token_capacity"],
            "max_input_tokens": route["max_input_tokens"],
            "max_output_tokens": route["max_output_tokens"],
            "max_concurrency": route["max_concurrency"],
            "context_length": route["context_length"],
            "max_model_len": route["max_model_len"],
            "max_context_tokens": route["max_context_tokens"],
            "output_token_limit": route["output_token_limit"],
            "tokens_per_second": route["tokens_per_second"],
            "benchmark_tps": route["benchmark_tps"],
            "runtime": route["runtime"],
            "capabilities": capability_names,
            "input_modalities": input_modalities(capability_names),
            "multimodal_parameters": (
                runtime_multimodal_parameters(deployment.runtime)
                if set(capability_names).intersection({"image", "video"})
                else []
            ),
        }
        route["limits"] = {
            "context_window": route["context_window"],
            "configured_context_length": route["configured_context_length"],
            "runtime_token_capacity": route["runtime_token_capacity"],
            "max_input_tokens": route["max_input_tokens"],
            "max_output_tokens": route["max_output_tokens"],
            "max_concurrency": route["max_concurrency"],
        }
        route["capability_names"] = capability_names
        levels = deployment_reasoning_levels(deployment)
        if levels and "chat" in capability_names:
            common_levels = [
                level for level in levels
                if all(level in deployment_reasoning_levels(member) for member in members)
            ]
            if common_levels:
                route["reasoning_levels"] = common_levels
                route["supported_reasoning_levels"] = [
                    {"effort": level} for level in common_levels
                ]

    upstream_status = await _merge_upstream_models(request, db, routes)
    return {
        "object": "list",
        "data": list(routes.values()),
        "upstream": upstream_status,
    }


async def _merge_upstream_models(
    request: Request,
    db: Session,
    routes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Append upstream models to the local routes, local routes always winning.

    An unreachable upstream must never break local model discovery, so failures
    only surface through the additive `upstream` status field.
    """
    config = (
        None
        if getattr(request.state, "magpie_local_only", False)
        else resolve_upstream_gateway(db, request.app.state.secret_box, request.app.state.settings)
    )
    if config is None:
        return {"status": "unset", "detail": None}

    cache: UpstreamModelCache = request.app.state.upstream_model_cache
    models = cache.get(config.cache_key)
    if models is None:
        try:
            models = await run_in_threadpool(fetch_upstream_models, config)
        except (httpx.HTTPError, ValueError) as exc:
            return {"status": "unavailable", "detail": bounded_probe_detail(exc)}
        cache.set(config.cache_key, models)

    # Magpie's DGX provider points back to these same local deployments.
    magpie_local_aliases = (
        {f"dgx-local/{name}" for name in routes}
        if request.app.state.settings.magpie_enabled
        and config.base_url.rstrip("/") in {"http://127.0.0.1:3425", "http://127.0.0.1:3425/v1"}
        else set()
    )
    for raw in models:
        route_name = raw["id"]
        if route_name in routes or route_name in magpie_local_aliases:
            continue
        if not config.allows_model(route_name):
            # Hidden upstream models are neither advertised nor served.
            continue
        routes[route_name] = upstream_model_entry(raw)
    return {"status": "ok", "detail": None}


@router.get("/v1/models/{model:path}")
async def openai_model(model: str, request: Request, key: GatewayKey, db: GatewayDb) -> Any:
    for item in (await openai_models(request, key, db))["data"]:
        if item["id"] == model:
            return item
    return openai_error(f"Model '{model}' was not found or is not healthy", status_code=404)


def _track_activity(request: Request) -> Callable[[], None]:
    """Count one in-flight gateway request and return an idempotent release.

    Every inference entry point uses this so local, Responses, and forwarded
    upstream traffic all contribute to the reported concurrency.
    """
    activity: GatewayActivity = request.app.state.gateway_activity
    activity.start()
    finished = False
    finish_lock = Lock()

    def finish() -> None:
        nonlocal finished
        with finish_lock:
            if finished:
                return
            finished = True
        activity.finish()

    return finish


async def _proxy(
    endpoint: str,
    request: Request,
    db: Session,
    required_capability: str,
) -> Any:
    """Track concurrency across every routing outcome of one inference request.

    Streaming responses release the slot when their relay finishes, so the
    handler itself only releases the non-streaming paths.
    """
    finish_request = _track_activity(request)
    try:
        response = await _dispatch_proxy(
            endpoint, request, db, required_capability, finish_request
        )
    except Exception:
        finish_request()
        raise
    if not isinstance(response, StreamingResponse):
        finish_request()
    return response


async def _dispatch_proxy(
    endpoint: str,
    request: Request,
    db: Session,
    required_capability: str,
    on_finished: Callable[[], None],
) -> Any:
    try:
        body = await request.json()
    except ValueError:
        return openai_error("Request body must be valid JSON", status_code=400)
    model = body.get("model") if isinstance(body, dict) else None
    if not model:
        return openai_error("The model field is required", status_code=400)
    normalized_body = dict(body)
    requested_modalities: set[str] = set()
    requested_runtime: str | None = None
    if endpoint == "/v1/chat/completions":
        try:
            normalized_body, requested_modalities = normalize_multimodal_chat_body(
                normalized_body
            )
            requested_runtime = requested_multimodal_runtime(normalized_body)
        except MultimodalRequestError as exc:
            return openai_error(str(exc), status_code=400)
    required_capabilities = {required_capability, *requested_modalities}
    deployment = select_routed_deployment(
        db,
        str(model),
        required_capabilities,
        runtime=requested_runtime,
    )
    if not deployment:
        base_deployment = select_routed_deployment(db, str(model), required_capability)
        if base_deployment is not None and (requested_modalities or requested_runtime):
            requested = ", ".join(sorted(requested_modalities)) or requested_runtime
            return openai_error(
                f"Model '{model}' does not support the requested multimodal input or "
                f"runtime parameters: {requested}",
                status_code=400,
            )
        if select_routed_deployment(db, str(model), "image_generation") is not None:
            return openai_error("请在面板的图片生成页面调用此模型", status_code=400)
        if select_routed_deployment(db, str(model), "decision") is not None:
            return openai_error(
                "Laya accepts state + questions at /v1/decisions, not chat generation",
                status_code=400,
            )
        if required_capability == "decision":
            return openai_error("Decision model is unavailable", status_code=404)
        # Not hosted here: forward to the configured upstream gateway.
        return await _proxy_fallback(
            request, db, endpoint, normalized_body, on_finished=on_finished
        )
    adapter = adapter_for_runtime(deployment.runtime)
    normalized_body = adapter.adapt_request(endpoint, normalized_body).body
    defaults, supported = deployment_generation_settings(deployment)
    normalized_body = normalize_reasoning_effort(
        normalized_body,
        deployment=deployment,
    )
    effective_defaults = dict(defaults)
    if _is_qwen4_native_deployment(deployment) and _is_qwen4_thinking_disabled(normalized_body):
        effective_defaults.update(_QWEN4_NON_THINKING_DEFAULTS)
    merged_body, applied = merge_generation_defaults(
        endpoint,
        normalized_body,
        effective_defaults,
        supported=supported,
    )
    if applied:
        record_audit(
            db,
            actor="gateway",
            action="gateway.defaults.apply",
            resource_type="deployment",
            resource_id=deployment.id,
            details={
                "endpoint": endpoint,
                "model": str(model),
                "applied_fields": applied,
            },
        )
        db.commit()
    return await proxy_openai_request(
        request,
        deployment,
        endpoint,
        merged_body,
        adapter,
        on_finished=on_finished,
    )


def _fallback_headers(config: UpstreamGatewayConfig) -> dict[str, str]:
    """Build the upstream authorization header from the resolved configuration."""
    if not config.api_key:
        return {}
    return {"authorization": f"Bearer {config.api_key}"}


async def _proxy_fallback(
    request: Request,
    db: GatewayDb,
    endpoint: str,
    body: Mapping[str, Any],
    on_finished: Callable[[], None] | None = None,
) -> Response:
    """Forward a request for a non-local model to the configured upstream gateway.

    The fallback target speaks the same wire API, so the body is forwarded
    verbatim. `authorization` is supplied by the fallback key when configured,
    otherwise the caller's own bearer token is reused.
    """
    config = (
        None
        if getattr(request.state, "magpie_local_only", False)
        else resolve_upstream_gateway(db, request.app.state.secret_box, request.app.state.settings)
    )
    requested_model = str(body.get("model"))
    if config is None or not config.allows_model(requested_model):
        # Not configured, or deliberately not offered by this gateway.
        if on_finished:
            on_finished()
        return openai_error(
            f"Model '{requested_model}' was not found or is not healthy",
            status_code=404,
        )
    base_url = config.base_url
    fallback_headers = _fallback_headers(config)

    forward_body = dict(body)
    forward_headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower()
        not in {
            "host",
            "content-length",
            "authorization",
            "accept-encoding",
            "cookie",
            "x-api-key",
            "x-csrf-token",
        }
    }
    forward_headers.update(fallback_headers)
    if "authorization" not in forward_headers:
        caller_auth = request.headers.get("authorization")
        if caller_auth:
            forward_headers["authorization"] = caller_auth

    started_at = time.perf_counter()
    client = httpx.AsyncClient(timeout=upstream_inference_timeout(), trust_env=False)
    upstream_request = client.build_request(
        "POST",
        upstream_request_url(base_url, endpoint),
        json=forward_body,
        headers=forward_headers,
    )
    try:
        upstream = await client.send(upstream_request, stream=bool(forward_body.get("stream")))
    except httpx.HTTPError as exc:
        await client.aclose()
        record_request_metric(
            request.app.state.database.session_factory,
            model=str(body.get("model")),
            endpoint=endpoint,
            status_code=502,
            started_at=started_at,
        )
        if on_finished:
            on_finished()
        return openai_error(
            f"Fallback gateway is unavailable: {exc}", status_code=502
        )

    if not forward_body.get("stream"):
        content = await upstream.aread()
        status_code = upstream.status_code
        content_type = upstream.headers.get("content-type", "application/json")
        await upstream.aclose()
        await client.aclose()
        record_request_metric(
            request.app.state.database.session_factory,
            model=str(body.get("model")),
            endpoint=endpoint,
            status_code=status_code,
            started_at=started_at,
            usage=extract_usage_from_json(content),
        )
        if on_finished:
            on_finished()
        return Response(content=content, status_code=status_code, media_type=content_type)

    scanner = UsageScanner()

    async def relay() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                scanner.feed(chunk)
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()
            record_request_metric(
                request.app.state.database.session_factory,
                model=str(body.get("model")),
                endpoint=endpoint,
                status_code=upstream.status_code,
                started_at=started_at,
                usage=scanner.usage,
            )
            if on_finished:
                on_finished()

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    if content_type := upstream.headers.get("content-type"):
        headers["content-type"] = content_type
    return StreamingResponse(relay(), status_code=upstream.status_code, headers=headers)


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    _: GatewayKey,
    db: GatewayDb,
):
    return await _proxy("/v1/chat/completions", request, db, "chat")


@router.post("/v1/completions")
async def completions(request: Request, _: GatewayKey, db: GatewayDb):
    return await _proxy("/v1/completions", request, db, "completion")


@router.post("/v1/decisions")
async def decisions(request: Request, _: GatewayKey, db: GatewayDb) -> Any:
    return await _proxy("/v1/decisions", request, db, "decision")


@router.post("/v1/embeddings")
async def embeddings(request: Request, _: GatewayKey, db: GatewayDb):
    return await _proxy("/v1/embeddings", request, db, "embedding")


async def _translate_responses_stream(
    upstream: httpx.Response,
    translator: ResponsesStreamTranslator,
    on_raw_chunk: Callable[[bytes], None] | None = None,
) -> AsyncIterator[bytes]:
    """Re-express an upstream chat SSE stream as Responses SSE frames.

    `on_raw_chunk` observes the untouched upstream bytes so callers can meter
    usage without altering what is relayed.
    """
    for frame in translator.start():
        yield frame

    buffer = b""
    try:
        async for chunk in upstream.aiter_bytes():
            if on_raw_chunk is not None:
                on_raw_chunk(chunk)
            buffer += chunk
            events, buffer = parse_chat_sse_frames(buffer)
            for event in events:
                for frame in translator.feed(event):
                    yield frame
        # Flush a trailing event that arrived without its final delimiter.
        if buffer.strip():
            events, _ = parse_chat_sse_frames(buffer + b"\n\n")
            for event in events:
                for frame in translator.feed(event):
                    yield frame
        for frame in translator.finish():
            yield frame
        yield b"data: [DONE]\n\n"
    finally:
        await upstream.aclose()


@router.post(RESPONSES_ENDPOINT)
async def responses(
    request: Request,
    key: GatewayKey,
    db: GatewayDb,
):
    """OpenAI Responses API endpoint backed by the managed chat runtimes."""
    finish_request = _track_activity(request)
    try:
        response = await _dispatch_responses(request, key, db, finish_request)
    except Exception:
        finish_request()
        raise
    if not isinstance(response, StreamingResponse):
        finish_request()
    return response


async def _dispatch_responses(
    request: Request,
    _: GatewayKey,
    db: GatewayDb,
    on_finished: Callable[[], None],
) -> Any:
    try:
        body = await request.json()
    except ValueError:
        return openai_error("Request body must be valid JSON", status_code=400)
    if not isinstance(body, dict):
        return openai_error("Request body must be a JSON object", status_code=400)
    model = body.get("model")
    if not model:
        return openai_error("The model field is required", status_code=400)

    deployment = select_routed_deployment(db, str(model), "chat")
    if not deployment:
        # Not hosted here: hand the request to the configured upstream gateway,
        # which speaks the same Responses wire API.
        return await _proxy_fallback(
            request, db, RESPONSES_ENDPOINT, body, on_finished=on_finished
        )

    config = deployment.config if isinstance(deployment.config, Mapping) else {}
    spec = config.get("spec") if isinstance(config.get("spec"), Mapping) else {}
    try:
        chat_body, _ = responses_to_chat_request(
            body,
            model=deployment.api_model_name,
            thinking_toggle=(
                not deployment_reasoning_levels(deployment)
                and uses_thinking_toggle(spec.get("chat_template_kwargs"))
            ),
            native_qwen4=_is_qwen4_native_deployment(deployment),
        )
    except ResponsesTranslationError as exc:
        return openai_error(str(exc), status_code=400)

    # Only the model name counts as routing input; drop it before normalising so
    # the deployment's own api_model_name is not mistaken for a model override.
    routing_body = {key: value for key, value in chat_body.items() if key != "model"}
    adapter = adapter_for_runtime(deployment.runtime)
    routing_body = adapter.adapt_request(RESPONSES_ENDPOINT, routing_body).body
    normalized_body = normalize_reasoning_effort(
        routing_body,
        deployment=deployment,
    )

    upstream_body = {"model": deployment.api_model_name, **normalized_body}
    timeout = upstream_inference_timeout()
    client = httpx.AsyncClient(timeout=timeout, trust_env=False)
    upstream_request = client.build_request(
        "POST", f"{deployment.endpoint_url}/v1/chat/completions", json=upstream_body
    )
    started_at = time.perf_counter()
    try:
        upstream = await client.send(upstream_request, stream=bool(upstream_body.get("stream")))
    except httpx.HTTPError as exc:
        await client.aclose()
        record_request_metric(
            request.app.state.database.session_factory,
            model=deployment.api_model_name,
            endpoint=RESPONSES_ENDPOINT,
            status_code=502,
            started_at=started_at,
        )
        on_finished()
        return openai_error(
            f"Upstream inference service is unavailable: {exc}", status_code=502
        )

    if upstream.is_error:
        content = await upstream.aread()
        await upstream.aclose()
        await client.aclose()
        record_request_metric(
            request.app.state.database.session_factory,
            model=deployment.api_model_name,
            endpoint=RESPONSES_ENDPOINT,
            status_code=upstream.status_code,
            started_at=started_at,
        )
        on_finished()
        return Response(
            content=adapter.normalize_error(content, status_code=upstream.status_code),
            status_code=upstream.status_code,
            media_type="application/json",
        )

    if not upstream_body.get("stream"):
        try:
            payload = await upstream.aread()
            await upstream.aclose()
        finally:
            await client.aclose()
        try:
            parsed = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            record_request_metric(
                request.app.state.database.session_factory,
                model=deployment.api_model_name,
                endpoint=RESPONSES_ENDPOINT,
                status_code=502,
                started_at=started_at,
            )
            on_finished()
            return openai_error(
                "Upstream inference service returned an unreadable response", status_code=502
            )
        translated = ResponsesTurnTranslator(model=deployment.api_model_name).from_chat_response(
            parsed
        )
        record_request_metric(
            request.app.state.database.session_factory,
            model=deployment.api_model_name,
            endpoint=RESPONSES_ENDPOINT,
            status_code=upstream.status_code,
            started_at=started_at,
            usage=extract_usage_from_json(payload),
        )
        on_finished()
        return JSONResponse(content=translated)

    translator = ResponsesStreamTranslator(model=deployment.api_model_name)
    headers = {
        "content-type": "text/event-stream",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    scanner = UsageScanner()

    async def relay() -> AsyncIterator[bytes]:
        try:
            async for frame in _translate_responses_stream(
                upstream, translator, scanner.feed
            ):
                yield frame
        finally:
            record_request_metric(
                request.app.state.database.session_factory,
                model=deployment.api_model_name,
                endpoint=RESPONSES_ENDPOINT,
                status_code=upstream.status_code,
                started_at=started_at,
                usage=scanner.usage,
            )
            on_finished()

    return StreamingResponse(
        relay(),
        status_code=upstream.status_code,
        headers=headers,
    )


@router.get("/v1/responses/{response_id}")
def retrieve_response(response_id: str, _: GatewayKey, db: GatewayDb) -> Any:
    """The gateway keeps no response state, so retrieval always misses."""
    return openai_error(
        f"Response '{response_id}' was not found. The DGX Spark gateway does not "
        "persist responses; resend the full conversation instead.",
        status_code=404,
    )


IMAGE_TASK_POLL_SECONDS = 0.5
IMAGE_TASK_TIMEOUT_SECONDS = 300.0
IMAGE_MODEL_START_TIMEOUT_SECONDS = 300.0


def _align_image_size(value: int) -> int:
    return max(512, min(2816, (value + 31) // 32 * 32))


def _sniff_image_mime(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _image_data_url(raw: bytes, declared: str | None) -> str:
    allowed_mimes = {"image/png", "image/jpeg", "image/webp"}
    mime = declared if declared in allowed_mimes else _sniff_image_mime(raw)
    if mime is None:
        raise ValueError("参考图仅支持 PNG、JPEG、WebP")
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def _image_spec_from_body(body: dict[str, Any], model_path: str) -> Any:
    from app.image_schema import ImageRequest, image_model_profile

    profile = image_model_profile(model_path)
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required")
    references: list[str] = []
    for field in ("image", "images"):
        value = body.get(field)
        if isinstance(value, str):
            references.append(value)
        elif isinstance(value, list):
            references.extend(item for item in value if isinstance(item, str))
    if len(references) > 3:
        raise ValueError("最多上传 3 张参考图，每张不超过 16 MiB")
    steps = body.get("steps")
    if steps not in profile["steps"]:
        steps = profile["default_steps"]
    payload: dict[str, Any] = {
        "prompt": prompt.strip(),
        "images": references,
        "steps": steps,
        "operation": "generate",
    }
    seed = body.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed <= 2**32 - 1:
        payload["seed"] = seed
    size = body.get("size")
    if isinstance(size, str) and "x" in size.lower():
        width_text, _, height_text = size.lower().partition("x")
        try:
            width, height = int(width_text), int(height_text)
        except ValueError:
            width = height = 0
        if width > 0 and height > 0:
            payload.update({
                "aspect_ratio": "custom",
                "width": _align_image_size(width),
                "height": _align_image_size(height),
            })
    return ImageRequest.model_validate(payload)


def _await_task_outcome(request: Request, task_id: str, timeout: float) -> tuple[str, str | None]:
    """Block in a worker thread until any panel task reaches a terminal state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with request.app.state.database.session_factory() as session:
            task = session.get(TaskRecord, task_id)
            status = task.status if task else "failed"
            if status == "succeeded":
                return ("succeeded", None)
            if status not in {"queued", "running"}:
                return ("failed", (task.error if task else None) or "任务失败")
        time.sleep(IMAGE_TASK_POLL_SECONDS)
    return ("timeout", "等待超时，请稍后重试")


def _await_image_task(request: Request, task_id: str, timeout: float) -> tuple[str, Any]:
    """Block in a worker thread until the panel image task reaches a terminal state."""
    status, error = _await_task_outcome(request, task_id, timeout)
    if status != "succeeded":
        return (status, error)
    path = request.app.state.image_studio_service.directory(task_id) / "output.png"
    return ("succeeded", path.read_bytes() if path.is_file() else None)


def _find_stopped_image_deployment(db: Session, model: str) -> Deployment | None:
    rows = list(db.scalars(select(Deployment).where(
        Deployment.runtime == "viggle", Deployment.managed.is_(True))))
    matches = [item for item in rows if deployment_route_name(item) == model]
    return matches[0] if matches else None


def _ensure_image_model_started(
    request: Request, db: Session, deployment: Deployment,
) -> str | None:
    """Activate a stopped image deployment through the panel's own task queue."""
    # create_task reuses a live activation and re-keys a finished one, so this
    # converges on the task that will (re)start the deployment either way.
    task = request.app.state.task_engine.create_task(
        db, task_type="image.activate",
        title=f"切换生图模型：{deployment.name}",
        input_json={"deployment_id": deployment.id},
        idempotency_key=f"image:activate:{deployment.id}", commit=False)
    db.commit()
    request.app.state.task_engine.notify()
    status, error = _await_task_outcome(request, task.id, IMAGE_MODEL_START_TIMEOUT_SECONDS)
    if status != "succeeded":
        return error or "生图模型启动失败"
    db.refresh(deployment)
    if deployment.status != "running":
        return "生图模型未能进入运行状态，请到面板检查模型日志"
    return None


@router.post("/v1/images/generations")
@router.post("/v1/images/edits")
async def images_generations(request: Request, _: GatewayKey, db: GatewayDb) -> Any:
    """OpenAI-compatible image calls backed by the panel's own image-studio queue."""
    finish_request = _track_activity(request)
    try:
        return await _dispatch_image(request, db)
    finally:
        finish_request()


async def _dispatch_image(request: Request, db: Session) -> Any:
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if content_type == "application/json":
        try:
            body = await request.json()
        except ValueError:
            return openai_error("Request body must be valid JSON", status_code=400)
        if not isinstance(body, dict):
            return openai_error("Request body must be a JSON object", status_code=400)
    elif content_type == "multipart/form-data":
        form = await request.form()
        body = {key: value for key, value in form.items() if isinstance(value, str)}
        references: list[str] = []
        for key, value in form.multi_items():
            if not key.startswith("image") or not hasattr(value, "read"):
                continue
            references.append(_image_data_url(await value.read(), value.content_type or None))
        if references:
            body["images"] = references
    else:
        return openai_error("Image requests must be JSON or multipart/form-data", status_code=415)
    model = body.get("model")
    if not model:
        return openai_error("The model field is required", status_code=400)
    # Magpie may forward the catalog-qualified id; route names never carry it.
    body["model"] = str(model).removeprefix("dgx-local/")
    return await run_in_threadpool(_run_image_request, request, body, request.url.path)


def _run_image_request(request: Request, body: dict[str, Any], endpoint: str) -> Any:
    from app.api.images import check_image_queue

    model = str(body["model"])
    with request.app.state.database.session_factory() as db:
        deployment = select_routed_deployment(db, model, "image_generation")
        if deployment is None:
            stopped = _find_stopped_image_deployment(db, model)
            if stopped is None:
                return openai_error(
                    f"Image model '{model}' was not found or is not running on this gateway",
                    status_code=404,
                )
            error = _ensure_image_model_started(request, db, stopped)
            if error:
                return openai_error(error, status_code=503)
            db.expire_all()
            deployment = select_routed_deployment(db, model, "image_generation")
            if deployment is None:
                return openai_error("生图模型已启动但尚未通过健康检查，请稍后重试", status_code=503)
        config = deployment.config if isinstance(deployment.config, Mapping) else {}
        try:
            spec = _image_spec_from_body(body, str(config.get("model_path", "")))
        except ValueError as exc:
            return openai_error(str(exc)[:600], status_code=400)
        try:
            check_image_queue(db)
        except Exception as exc:
            detail = getattr(exc, "detail", None)
            return openai_error(
                str(detail or exc)[:300],
                status_code=int(getattr(exc, "status_code", 409)),
            )
        engine = request.app.state.task_engine
        service = request.app.state.image_studio_service
        task = engine.create_task(
            db,
            task_type="image.generate",
            title="图片编辑" if spec.images else "文生图",
            input_json={},
            commit=False,
        )
        try:
            image_headers = service.save_inputs(task.id, spec)
        except Exception as exc:
            db.rollback()
            shutil.rmtree(service.directory(task.id), ignore_errors=True)
            return openai_error(f"无法保存请求参考图：{exc}", status_code=400)
        task.input_json = {
            "deployment_id": deployment.id,
            "request": spec.model_dump(mode="json", exclude={"images"}),
            "image_headers": image_headers,
        }
        record_audit(
            db,
            actor="gateway",
            action="image.generate",
            resource_type="task",
            resource_id=task.id,
            details={"deployment_id": deployment.id, "endpoint": endpoint,
                     "reference_count": len(spec.images)},
        )
        db.commit()
        engine.notify()
        task_id = task.id
    status, payload = _await_image_task(request, task_id, IMAGE_TASK_TIMEOUT_SECONDS)
    if status != "succeeded" or payload is None:
        return openai_error(
            str(payload or "图片生成失败"),
            status_code=504 if status == "timeout" else 502,
        )
    return JSONResponse({
        "created": int(time.time()),
        "data": [{"b64_json": base64.b64encode(payload).decode()}],
    })


@router.get("/api/gateway/stats")
def gateway_stats(request: Request, _: Admin, db: GatewayDb) -> dict[str, Any]:
    total = db.scalar(select(func.count(RequestMetric.id))) or 0
    failed = (
        db.scalar(select(func.count(RequestMetric.id)).where(RequestMetric.status_code >= 400)) or 0
    )
    avg_latency = db.scalar(select(func.avg(RequestMetric.latency_ms))) or 0
    prompt_tokens = db.scalar(select(func.sum(RequestMetric.prompt_tokens))) or 0
    completion_tokens = db.scalar(select(func.sum(RequestMetric.completion_tokens))) or 0
    cutoff = datetime.now(UTC) - timedelta(minutes=1)
    requests_last_minute = (
        db.scalar(select(func.count(RequestMetric.id)).where(RequestMetric.created_at >= cutoff))
        or 0
    )
    window_seconds = request.app.state.settings.gateway_throughput_window_seconds
    window_cutoff = datetime.now(UTC) - timedelta(seconds=window_seconds)
    recent_prompt_tokens = (
        db.scalar(
            select(func.sum(RequestMetric.prompt_tokens)).where(
                RequestMetric.created_at >= window_cutoff
            )
        )
        or 0
    )
    recent_completion_tokens = (
        db.scalar(
            select(func.sum(RequestMetric.completion_tokens)).where(
                RequestMetric.created_at >= window_cutoff
            )
        )
        or 0
    )
    return {
        "total_requests": total,
        "failed_requests": failed,
        "error_rate": failed / total if total else 0,
        "average_latency_ms": round(float(avg_latency), 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "requests_last_minute": requests_last_minute,
        "tokens_per_second": round(
            (recent_prompt_tokens + recent_completion_tokens) / window_seconds,
            2,
        ),
        "throughput_window_seconds": window_seconds,
        "active_requests": request.app.state.gateway_activity.current,
    }
