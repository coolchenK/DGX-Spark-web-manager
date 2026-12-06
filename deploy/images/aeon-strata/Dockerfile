FROM scratch AS releases
ADD https://github.com/Niko1221/Strata/releases/download/v0.2.18/strata-engine-0.1.64-linux-aarch64-cuda-cuda13.tar.gz /engine.tar.gz
ADD https://github.com/Niko1221/Strata/releases/download/v0.2.18/strata-control-0.1.64-linux-aarch64.tar.gz /control.tar.gz

FROM ubuntu:24.04
RUN --mount=type=bind,from=releases,target=/releases \
    cd /releases && \
    echo '8e3aaf70a27a26de04bab62e42d151eaa01c33b8c9bdd9839018fd5c54f4778b  engine.tar.gz' | sha256sum -c - && \
    echo '97f47f123d4a5af09a72fe0a3fa43c4a5d0b4f13ddc11d856b0d7f27b64558c4  control.tar.gz' | sha256sum -c - && \
    mkdir -p /opt/strata/engine /opt/strata/control && \
    tar xzf engine.tar.gz -C /opt/strata/engine && \
    tar xzf control.tar.gz -C /opt/strata/control
# Let the Terminal identify this pack by its GGUF header even though its public name contains NVFP4.
RUN /opt/strata/control/python/bin/python3 - <<'PY'
from pathlib import Path
path = Path("/opt/strata/control/strata_control/drafting.py")
source = path.read_text()
guard = 'family is None and not _EXCLUDED_NAME.search(str(name or ""))'
replacement = 'family is None and (name == "aeon3.8-flash-next-ultimate-nvfp4-xs" or not _EXCLUDED_NAME.search(str(name or "")))'
assert source.count(guard) == 1
path.write_text(source.replace(guard, replacement))
PY
COPY aeon-xs.json /etc/strata/aeon-xs.json
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 8000
ENTRYPOINT ["/opt/strata/control/bin/strata", "serve"]
CMD ["--config", "/etc/strata/aeon-xs.json", "--host", "0.0.0.0", "--port", "8000", "--parallel", "4"]
