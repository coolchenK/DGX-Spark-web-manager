import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'backend/app'))
sys.path.insert(0, str(Path(__file__).parent))
from image_schema import QWEN_TURBO_REPOSITORY
from qwen_server import prepare_request
from workflow import build_workflow, SIGMAS

MODEL = f'/models/{QWEN_TURBO_REPOSITORY}/snapshots/test'


def test_native_edit_preserves_reference_and_matches_output_geometry():
    raw = io.BytesIO()
    Image.new('RGB', (600, 900), 'red').save(raw, format='PNG')
    reference = 'data:image/png;base64,' + base64.b64encode(raw.getvalue()).decode()
    spec, width, height, images = prepare_request({'prompt': 'edit', 'steps': 8, 'images': [reference]}, MODEL)
    assert (width, height) == (832, 1248)
    assert images[0].size == (width, height)
    graph = build_workflow(spec.prompt, width, height, 42, ['reference.png'], 'job')
    assert graph['text']['inputs']['images.image_1'] == ['ref1', 0]
    assert graph['text']['inputs']['vae'] == ['vae', 0]
    assert graph['sample']['inputs']['latent_image'] == ['text', 2]


def test_text_to_image_dimensions_and_official_schedule():
    _, w, h, refs = prepare_request({'prompt': 'test', 'steps': 8, 'aspect_ratio': '2:3'}, MODEL)
    graph = build_workflow('test', w, h, 42, refs, 'job')
    assert graph['latent']['inputs'] == {'width': 832, 'height': 1248, 'batch_size': 1}
    assert graph['guider']['inputs']['cfg'] == 1
    assert len(SIGMAS) == 9 and SIGMAS[1] == 0.978453 and SIGMAS[-1] == 0
    with pytest.raises(ValueError):
        prepare_request({'prompt': 'test', 'steps': 2}, MODEL)
    with pytest.raises(Exception):
        prepare_request({'prompt': 'test', 'steps': 8, 'images': ['data:image/png;base64,eA==']}, MODEL)


def test_additional_panorama_reference_stays_within_pixel_budget():
    raw = io.BytesIO()
    Image.new('RGB', (12000, 100), 'blue').save(raw, format='PNG')
    ref = 'data:image/png;base64,' + base64.b64encode(raw.getvalue()).decode()
    _, _, _, images = prepare_request({'prompt': 'compose', 'steps': 8, 'images': [ref, ref]}, MODEL)
    assert all(image.width * image.height < 1.1 * 1024**2 for image in images)


def test_check_memory_counts_cpu_offloaded_weights(tmp_path, monkeypatch):
    import asyncio
    import qwen_server

    gib = 1024**3
    for name, size in zip(qwen_server.QWEN_TURBO_FILES, (4 * gib, 9 * gib, 1 * gib)):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as fh:
            fh.truncate(size)

    class FakeResp:
        def json(self):
            return {"devices": [{"torch_vram_total": 512 * 1024**2, "torch_vram_free": 384 * 1024**2}]}

    class FakeClient:
        async def get(self, _url):
            return FakeResp()

    real_read_text = Path.read_text
    def fake_read_text(self, *args, **kwargs):
        if str(self) == "/proc/meminfo":
            return f"MemAvailable: {10 * 1024**2} kB\n"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    monkeypatch.setattr(qwen_server, "process_rss_gib", lambda _pid: 11.0)
    asyncio.run(qwen_server.check_memory(FakeClient(), str(tmp_path), 1024, 1024, 0, comfy_pid=1234))

    monkeypatch.setattr(qwen_server, "process_rss_gib", lambda _pid: 0.6)
    with pytest.raises(ValueError, match="内存不足"):
        asyncio.run(qwen_server.check_memory(FakeClient(), str(tmp_path), 1024, 1024, 0, comfy_pid=1234))
