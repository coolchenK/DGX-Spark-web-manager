FROM dgx-local/nitrofusion-image:0.1.1-cu130 AS comfy-base

ARG COMFY_REVISION=989d93d0d968e704c589ce0146bb18c77f6b50cc
USER root
WORKDIR /opt/ComfyUI
ADD comfy.tar.gz /tmp/comfy-source/
RUN cp -a /tmp/comfy-source/*/. /opt/ComfyUI/ && rm -rf /tmp/comfy-source \
    && python3 -m pip install --no-cache-dir -r requirements.txt
ENV PYTHONUNBUFFERED=1 USE_TF=0 COMFY_REVISION=${COMFY_REVISION}

FROM comfy-base AS runtime
COPY image_schema.py qwen_server.py workflow.py /opt/qwen-image/
WORKDIR /opt/qwen-image
ENTRYPOINT ["python3", "/opt/qwen-image/qwen_server.py"]
