import json
import struct
from types import SimpleNamespace

import pytest
from app.runtime.base import ResolvedDeploymentSpec
from app.runtime.vllm import (
    ORCA_FLASH_GB10_IMAGE,
    ORCA_FLASH_PLE_BYTES,
    ORCA_FLASH_REPOSITORY,
    ORCA_FLASH_REVISION,
    ORCA_FLASH_V033_IMAGE,
    VllmAdapter,
)
from app.services.deployments import DeploymentService


def checkpoint(tmp_path):
    path = tmp_path / ORCA_FLASH_REPOSITORY / "snapshots" / ORCA_FLASH_REVISION
    path.mkdir(parents=True)
    size = 2500012 * 160 * 2
    header = {
        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight": {
            "dtype": "BF16", "shape": [2500012, 160], "data_offsets": [i * size, (i + 1) * size]
        } for i in range(128)
    }
    encoded = json.dumps(header).encode()
    with (path / "model-00002-of-00017.safetensors").open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)) + encoded)
        stream.truncate(8 + len(encoded) + ORCA_FLASH_PLE_BYTES)
    return path


@pytest.mark.parametrize("image", [ORCA_FLASH_V033_IMAGE, ORCA_FLASH_GB10_IMAGE])
def test_orca_image_selects_compatible_ple_graph_and_mtp(tmp_path, image):
    path = checkpoint(tmp_path)
    spec = ResolvedDeploymentSpec(
        name="Orca Flash", api_model_name="orca", runtime="vllm", image=image,
        model_path=str(path), context_length=262144, max_concurrency=5,
        base_container_model_path="/models/orca", speculative_runtime_method="mtp",
        base_model_root=str(tmp_path), base_host_model_root="/host/models",
        speculative={"method": "mtp", "num_speculative_tokens": 3},
    )
    adapter = VllmAdapter(allowed_images={image}, model_roots=(tmp_path,))
    command = adapter.command(spec)

    def value(flag):
        return command[command.index(flag) + 1]

    assert value("--max-model-len") == "262144"
    assert value("--max-num-seqs") == "5"
    graph = json.loads(value("--compilation-config"))
    mtp = json.loads(value("--speculative-config"))
    environment = adapter.environment(spec)
    client = SimpleNamespace(containers=SimpleNamespace(run=lambda image, **kwargs: kwargs))
    options = object.__new__(DeploymentService)._run_container(client, spec, adapter, "orca")
    if image == ORCA_FLASH_V033_IMAGE:
        assert options["cpuset_cpus"] == "5-9,15-19"
        assert graph["cudagraph_mode"] == "PIECEWISE"
        assert "vllm::ple_mmap_lookup_ids" in graph["splitting_ops"]
        assert environment["VLLM_USE_V2_MODEL_RUNNER"] == "1"
        assert environment["VLLM_PLE_MMAP"] == "1"
        assert mtp["draft_lm_head_quantization"] == "nvfp4"
        assert mtp["moe_backend"] == "auto"
        assert value("--moe-backend") == value("--linear-backend") == "b12x"
        assert value("--kv-cache-dtype") == "fp8_e4m3"
    else:
        assert "cpuset_cpus" not in options
        assert graph["cudagraph_mode"] == "FULL_DECODE_ONLY"
        assert "VLLM_PLE_MMAP" not in environment
        assert "draft_lm_head_quantization" not in mtp
        assert value("--kv-cache-dtype") == "auto"


def test_plain_upstream_image_cannot_allocate_orca_95g_ple(tmp_path):
    path = checkpoint(tmp_path)
    image = "vllm/vllm-openai:v0.32.0"
    adapter = VllmAdapter(allowed_images={image}, model_roots=(tmp_path,))
    spec = ResolvedDeploymentSpec(name="Orca", api_model_name="orca", runtime="vllm",
        image=image, model_path=str(path))
    with pytest.raises(ValueError, match="pinned Spark mmap runtime"):
        adapter.validate(spec)
