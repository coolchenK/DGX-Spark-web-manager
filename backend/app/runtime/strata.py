import httpx

from app.runtime.base import DeploymentSpec, RuntimeAdapter

STRATA_IMAGE = "dgx-local/aeon-strata:0.2.18"


def strata_loaded(endpoint: str, timeout: float = 3) -> bool:
    try:
        response = httpx.get(f"{endpoint}/health", timeout=timeout)
        response.raise_for_status()
        state = response.json()
        return isinstance(state, dict) and state.get("loaded") is True
    except (httpx.HTTPError, ValueError):
        return False


class StrataAdapter(RuntimeAdapter):
    runtime = "strata"

    def command(self, spec: DeploymentSpec) -> list[str]:
        return [
            "--config", "/etc/strata/aeon-xs.json",
            "--host", "0.0.0.0", "--port", "8000",
            "--parallel", str(spec.max_concurrency),
        ]

    def health_check(self, endpoint: str, *, timeout: float = 3) -> bool:
        return strata_loaded(endpoint, timeout)
