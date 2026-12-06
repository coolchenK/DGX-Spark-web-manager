from app.runtime.base import DeploymentSpec, RuntimeAdapter

TANDEM_IMAGE = "dgx-local/tandemllm:0.15.2-cu130"


class TandemAdapter(RuntimeAdapter):
    """Lifecycle and health probes for the imported TandemLLM launch contract."""

    runtime = "tandem"

    def command(self, spec: DeploymentSpec) -> list[str]:
        return [
            "--model", self.container_model_path(spec),
            "--served-model", spec.api_model_name,
            "--port", "8000",
            "--max-len", str(spec.context_length),
            "--parallel", str(spec.max_concurrency),
            "--side-max-len", str(spec.context_length),
        ]
