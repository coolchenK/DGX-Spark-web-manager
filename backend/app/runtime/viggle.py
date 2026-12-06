import json
from pathlib import Path

from app.image_schema import (
    BASE_REVISION,
    LORA_FILE,
    QWEN_TURBO_FILES,
    QWEN_TURBO_IMAGE,
    QWEN_TURBO_REPOSITORY,
    image_model_profile,
)
from app.runtime.base import DeploymentSpec, RuntimeAdapter

NITRO_REPOSITORY = "models--ChenDY--NitroFusion2"
NITRO_IMAGE = "dgx-local/nitrofusion-image:0.1.1-cu130"

class ViggleAdapter(RuntimeAdapter):
    runtime = "viggle"

    def __init__(self, *, runtime_token: str, **kwargs):
        super().__init__(**kwargs)
        self.runtime_token = runtime_token

    def validate(self, spec: DeploymentSpec) -> Path:
        path = super().validate(spec)
        if path.parent.parent.name == QWEN_TURBO_REPOSITORY:
            if spec.image != QWEN_TURBO_IMAGE or spec.quantization not in {
                None, "auto", "modelopt_fp4",
            }:
                raise ValueError("Qwen Image Turbo NVFP4 requires its dedicated ComfyUI runtime")
            if (
                spec.max_concurrency != 1
                or spec.speculative
                or spec.chat_template
                or spec.chat_template_kwargs
                or spec.generation_defaults.model_dump(exclude_none=True)
            ):
                raise ValueError("图片服务使用单任务队列和图片生成参数")
            if not all((path / name).is_file() for name in QWEN_TURBO_FILES):
                raise ValueError("请完整下载 NVFP4 扩散模型、INT8 文本编码器和 BF16 VAE")
            return path
        is_nitro = path.parent.parent.name == NITRO_REPOSITORY
        if (
            not is_nitro and (
            spec.speculative
            or spec.generation_defaults.model_dump(exclude_none=True)
            or spec.quantization not in {None, "auto"}
            )
        ):
            raise ValueError("Viggle uses image-generation settings from the image studio")
        if spec.max_concurrency != 1 or spec.chat_template or spec.chat_template_kwargs:
            raise ValueError("Viggle requires concurrency 1 and the original image pipeline")
        if is_nitro:
            if spec.image not in {NITRO_IMAGE, "dgx-local/nitrofusion-image:0.1.0-cu130"}:
                raise ValueError("NitroFusion2 requires the NitroFusion2 runtime image")
            if spec.quantization not in {None, "auto", "gguf"}:
                raise ValueError("NitroFusion2 uses its Q4_K_M GGUF weight")
            if not (path / "nf2-Q4_K_M.gguf").is_file():
                raise ValueError("Select the downloaded NitroFusion2 Q4_K_M snapshot")
            return path
        if (
            path.parent.name != "snapshots"
            or path.parent.parent.name != "models--Viggle--Qwen-Image-2.1-viggle-turbo"
        ):
            raise ValueError("Select the downloaded Viggle adapter snapshot")
        return path

    @staticmethod
    def base_path(model_path: Path) -> Path:
        return model_path.parents[2] / "models--Qwen--Qwen-Image-2.1" / "snapshots" / BASE_REVISION

    def check_model_compatibility(self, model_path: Path) -> dict:
        if model_path.parent.parent.name == QWEN_TURBO_REPOSITORY:
            missing = [name for name in QWEN_TURBO_FILES if not (model_path / name).is_file()]
            return {"compatible": not missing, "architectures": ["QwenImage21Pipeline"],
                    "reasons": [f"Missing {name}" for name in missing]}
        if model_path.parent.parent.name == NITRO_REPOSITORY:
            required = [
                model_path / "nf2-Q4_K_M.gguf",
                model_path / "transformer/config.json",
            ]
            missing = [str(p) for p in required if not p.is_file()]
            return {
                "compatible": not missing,
                "architectures": ["ZImagePipeline"],
                "reasons": [f"Missing {name}" for name in missing],
            }
        base = self.base_path(model_path)
        required = [
            model_path / LORA_FILE,
            model_path / "scheduler/scheduler_config.json",
            base / "model_index.json",
        ]
        missing = [str(p) for p in required if not p.is_file()]
        for sub in ("transformer", "text_encoder", "vae"):
            if not list((base / sub).glob("*.safetensors")):
                missing.append(f"base/{sub} weights")
            for index in (base / sub).glob("*.safetensors.index.json"):
                try:
                    shards = set(json.loads(index.read_text())["weight_map"].values())
                    missing.extend(
                        f"base/{sub}/{name}"
                        for name in shards
                        if not (index.parent / name).is_file()
                    )
                except (OSError, ValueError, KeyError, TypeError):
                    missing.append(f"base/{sub} valid weight index")
        return {
            "compatible": not missing,
            "architectures": ["QwenImage21Pipeline"],
            "reasons": [f"Missing {name}" for name in missing],
        }

    def resident_model_size(self, model_path: Path) -> int:
        if model_path.parent.parent.name in {NITRO_REPOSITORY, QWEN_TURBO_REPOSITORY}:
            return self.model_size(model_path)
        return self.model_size(model_path) + self.model_size(self.base_path(model_path))

    def openai_capabilities(self) -> list[str]:
        return ["image_generation", "image"]

    def entrypoint(self, spec: DeploymentSpec) -> list[str]:
        if Path(spec.model_path).parent.parent.name == QWEN_TURBO_REPOSITORY:
            return ["python3", "/opt/qwen-image/qwen_server.py"]
        if Path(spec.model_path).parent.parent.name == NITRO_REPOSITORY:
            return ["python3", "/opt/nitro/nitro_server.py"]
        return ["python3", "/opt/viggle/server.py"]

    def environment(self, spec: DeploymentSpec) -> dict[str, str]:
        cache = str(Path(self.container_model_path(spec)).parents[2])
        env = {"HF_HUB_CACHE": cache, "VIGGLE_API_KEY": self.runtime_token}
        if Path(spec.model_path).parent.parent.name == QWEN_TURBO_REPOSITORY:
            env.update({"IMAGE_API_KEY": self.runtime_token, "IMAGE_MEMORY_RESERVE_GIB": "1"})
        if Path(spec.model_path).parent.parent.name == NITRO_REPOSITORY:
            env.update({
                "NITRO_API_KEY": self.runtime_token,
                "NITRO_BASE_DIR": (
                    "/models/models--Tongyi-MAI--Z-Image-Turbo/snapshots/"
                    "f332072aa78be7aecdf3ee76d5c247082da564a6"
                ),
                "NITRO_TRANSFORMER_CONFIG": (
                    "/models/models--ChenDY--NitroFusion2/snapshots/"
                    "62d1a7000af9c46a0c4348d936bd7670ff33c1b9/transformer"
                ),
                "NITRO_TEXT_CONFIG": (
                    "/models/models--Qwen--Qwen3-4B/snapshots/"
                    "1cfa9a7208912126459214e8b04321603b3df60c"
                ),
                "NITRO_TEXT_GGUF": (
                    "/models/models--unsloth--Qwen3-4B-GGUF/snapshots/"
                    "22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q8_0.gguf"
                ),
                "NITRO_TOKENIZER": (
                    "/models/models--Qwen--Qwen3-4B/snapshots/"
                    "1cfa9a7208912126459214e8b04321603b3df60c"
                ),
                "NITRO_VAE": (
                    "/models/models--Comfy-Org--z_image_turbo/snapshots/"
                    "6fc90a3b1b653e935a0d175e260736de25b84df5/split_files/vae/ae.safetensors"
                ),
                "NITRO_VAE_CONFIG": (
                    "/models/models--Tongyi-MAI--Z-Image-Turbo/snapshots/"
                    "f332072aa78be7aecdf3ee76d5c247082da564a6/vae"
                ),
            })
        return env

    def command(self, spec: DeploymentSpec) -> list[str]:
        if Path(spec.model_path).parent.parent.name == NITRO_REPOSITORY:
            return [
                "--model-path", self.container_model_path(spec),
                "--served-model-name", spec.api_model_name,
                "--port", "8000",
            ]
        return [
            "--model-path",
            self.container_model_path(spec),
            "--served-model-name",
            spec.api_model_name,
            "--port",
            "8000",
        ]

    def preview(self, spec: DeploymentSpec) -> dict:
        result = super().preview(spec)
        result["image_studio"] = image_model_profile(spec.model_path)
        if Path(spec.model_path).parent.parent.name == QWEN_TURBO_REPOSITORY:
            result["api_example"] = "在「图片生成」切换文生图或图生图；支持上传 1–3 张参考图。"
            result["warnings"] = ["采用官方 8 步 Euler 时间表、CFG 1；按分辨率检查可用内存"]
            return result
        if Path(spec.model_path).parent.parent.name == NITRO_REPOSITORY:
            result["api_example"] = "在「图片生成」页面输入提示词；NitroFusion2 支持 1–4 步文生图。"
            result["warnings"] = ["NitroFusion2 Q4_K_M 为纯文生图模型，不支持参考图编辑"]
            return result
        result["api_example"] = "在「图片生成」页面输入提示词，或上传 1–3 张参考图进行编辑。"
        result["warnings"] = [
            "Large image generations may temporarily need 60–70 GiB unified memory"
        ]
        return result
