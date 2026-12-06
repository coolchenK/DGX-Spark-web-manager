from __future__ import annotations

import json
import struct
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

from app.runtime.base import DeploymentSpec, RuntimeAdapter

BASALT_IMAGE = "dgx-local/basalt:qwen4exp-6f472f6-cu130"
_BASALT_MAGIC = b"BASALTMF"
_RESIDENT_SECTION_PREFIXES = ("experts", "dense", "hc8", "mtp/", "dflash2", "dspark/")
_GGUF_RESIDENT_CAP_BYTES = 2 * 1024**3


def _find_basalt_file(model_path: Path) -> Path | None:
    if model_path.is_file() and model_path.suffix.lower() == ".basalt":
        return model_path
    if not model_path.is_dir():
        return None
    candidates = [
        path
        for path in model_path.rglob("*.basalt")
        if path.is_file() and not path.name.endswith(".aria2")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def inspect_basalt_pack(model_path: Path) -> dict[str, Any] | None:
    """Parse a .basalt v2 header to extract architecture, sections, and resident memory."""
    pack_file = _find_basalt_file(model_path)
    if pack_file is None:
        return None
    try:
        actual_size = pack_file.stat().st_size
        with pack_file.open("rb") as fh:
            header = fh.read(24)
            if len(header) < 24:
                return None
            magic, version, n_sections, file_bytes = struct.unpack("<8sIIQ", header)
            if magic != _BASALT_MAGIC or version != 2 or n_sections > 511:
                return None
            if file_bytes != actual_size:
                return None
            fh.seek(64)
            sections: dict[str, int] = {}
            meta_span: tuple[int, int] | None = None
            for _ in range(n_sections):
                rec = fh.read(128)
                if len(rec) < 128:
                    return None
                raw_name, offset, size = struct.unpack("<64sQQ", rec[:80])
                sec_name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                sections[sec_name] = size
                if sec_name == "meta":
                    meta_span = (offset, size)
            meta: dict[str, Any] = {}
            if meta_span is not None and meta_span[1] <= 32 * 1024 * 1024:
                fh.seek(meta_span[0])
                parsed = json.loads(fh.read(meta_span[1]).decode("utf-8", errors="replace"))
                if isinstance(parsed, dict):
                    meta = parsed
    except (OSError, struct.error, json.JSONDecodeError, ValueError):
        return None

    gguf_kv = meta.get("gguf_kv") if isinstance(meta.get("gguf_kv"), dict) else {}
    arch = str(meta.get("arch") or gguf_kv.get("general.architecture") or "").strip().lower()
    pack_name = str(meta.get("name") or pack_file.stem)
    chat_protocol = str(gguf_kv.get("tokenizer.chat_protocol") or "").strip().lower()
    block_count = gguf_kv.get(f"{arch}.block_count") or gguf_kv.get("qwen4exp.block_count")

    if arch == "qwen4exp" or "qwen4" in pack_name.lower() or "flash-next" in pack_name.lower():
        if (
            chat_protocol == "qwen4"
            or block_count == 40
            or "qwen4-35b" in pack_name.lower()
            or "35b-a3b" in pack_name.lower()
        ):
            architectures = ["Qwen4MoeForConditionalGeneration"]
        else:
            architectures = ["Qwen4ExpForConditionalGeneration"]
    elif arch:
        architectures = [arch]
    else:
        architectures = ["BasaltModel"]

    resident_bytes = 0
    for sec_name, size in sections.items():
        if sec_name in {"dense.index", "experts.layout", "mtp/dense.index", "mtp/draft_vocab"}:
            continue
        if any(sec_name == p or sec_name.startswith(p) for p in _RESIDENT_SECTION_PREFIXES):
            resident_bytes += size
    # The gguf section holds ~1-2 GiB of head/embeddings/norms plus the O_DIRECT PLE n-gram table.
    resident_bytes += min(sections.get("gguf", 0), _GGUF_RESIDENT_CAP_BYTES)
    if resident_bytes <= 0:
        resident_bytes = actual_size

    return {
        "file": pack_file,
        "name": pack_name,
        "arch": arch or "qwen4exp",
        "architectures": architectures,
        "sections": sections,
        "has_vision": "vision/mmproj" in sections,
        "has_dflash2": "dflash2" in sections,
        "has_mtp": "mtp/dense" in sections,
        "resident_bytes": resident_bytes,
        "file_bytes": actual_size,
        "context_length": (
            gguf_kv.get(f"{arch}.context_length") or gguf_kv.get("qwen4exp.context_length")
        ),
    }


def basalt_loaded(endpoint: str, timeout: float = 3) -> bool:
    try:
        response = httpx.get(f"{endpoint}/health", timeout=timeout)
        response.raise_for_status()
        state = response.json()
        return isinstance(state, dict) and state.get("loaded") is True
    except (httpx.HTTPError, ValueError):
        return False


class BasaltAdapter(RuntimeAdapter):
    """Runtime adapter for the Basalt Blackwell-native inference engine."""

    runtime = "basalt"

    def _container_pack_path(self, spec: DeploymentSpec) -> tuple[str, dict[str, Any]]:
        model_path = self.validate(spec)
        info = inspect_basalt_pack(model_path)
        if info is None:
            raise ValueError("No valid version 2 .basalt model file found under model_path")
        pack_file: Path = info["file"]
        base_container_path = PurePosixPath(self.container_model_path(spec))
        if model_path.is_file():
            return str(base_container_path), info
        rel = pack_file.relative_to(model_path)
        return str(base_container_path / PurePosixPath(*rel.parts)), info

    def check_model_compatibility(self, model_path: Path) -> dict[str, Any]:
        info = inspect_basalt_pack(model_path)
        if info is None:
            return {
                "compatible": False,
                "architectures": [],
                "weight_files": 0,
                "reasons": ["No valid version 2 .basalt pack file found"],
            }
        return {
            "compatible": True,
            "architectures": info["architectures"],
            "weight_files": 1,
            "reasons": [],
        }

    def resident_model_size(self, model_path: Path) -> int:
        info = inspect_basalt_pack(model_path)
        if info is not None:
            return int(info["resident_bytes"])
        return super().resident_model_size(model_path)

    def kv_cache_budget(self, spec: DeploymentSpec) -> int | None:
        # Basalt uses elastic INT8 KV (~1,056 B/cell); reserve a realistic 2-6 GiB working budget.
        raw_budget = spec.context_length * spec.max_concurrency * 512
        estimated = max(2 * 1024**3, min(raw_budget, 6 * 1024**3))
        return estimated

    def command(self, spec: DeploymentSpec) -> list[str]:
        container_pack, info = self._container_pack_path(spec)
        cmd = [
            "--model",
            container_pack,
            "--alias",
            spec.api_model_name,
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--allowed-host",
            "*",
            "--gpu",
            "0",
            "--max-context",
            str(spec.context_length),
            "--max-running",
            str(spec.max_concurrency),
            "--kv",
            "int8",
            "--mmap-experts",
            "--vram-reserve-mib",
            "2048",
            "--ram-reserve-mib",
            "2048",
        ]
        if info.get("has_vision"):
            cmd.extend(["--vision", "dynamic"])

        defaults = spec.generation_defaults
        sampling_flags = (
            ("temperature", "--temperature"),
            ("top_p", "--top-p"),
            ("top_k", "--top-k"),
            ("min_p", "--min-p"),
            ("presence_penalty", "--presence-penalty"),
            ("frequency_penalty", "--frequency-penalty"),
            ("repetition_penalty", "--repetition-penalty"),
        )
        for field_name, flag in sampling_flags:
            value = getattr(defaults, field_name, None)
            if value is not None:
                cmd.extend([flag, str(value)])

        if spec.speculative is not None:
            if spec.speculative.method == "mtp" and info.get("has_dflash2"):
                cmd.extend(["--drafter", "mtp"])
            elif spec.speculative.method == "dflash" and info.get("has_dflash2"):
                cmd.extend(["--drafter", "dflash2"])

        return cmd

    def health_check(self, endpoint: str, *, timeout: float = 3) -> bool:
        return basalt_loaded(endpoint, timeout)
