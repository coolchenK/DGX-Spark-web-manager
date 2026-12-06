FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/tmp/basalt-home \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/basalt/bin:$PATH \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv \
        libavformat60 libavcodec60 libavutil58 libswscale7 \
    && rm -rf /var/lib/apt/lists/*

COPY cuda13-lib/ /usr/local/cuda/lib64/
RUN echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda13.conf && ldconfig

WORKDIR /opt/basalt
COPY basalt/bin/ /opt/basalt/bin/
COPY basalt/serve/ /opt/basalt/serve/
COPY basalt/tools/ /opt/basalt/tools/
COPY basalt/data/ /opt/basalt/data/
COPY basalt/requirements.txt basalt/LICENSE basalt/THIRD_PARTY_LICENSES /opt/basalt/

RUN python3 -m venv /opt/basalt/.venv \
    && /opt/basalt/.venv/bin/pip install --no-cache-dir -r /opt/basalt/requirements.txt \
    && mkdir -p /tmp/basalt-home && chmod 1777 /tmp/basalt-home

EXPOSE 8000
ENTRYPOINT ["/opt/basalt/bin/basalt", "serve"]
