# CPU-only inference image: FastAPI + ONNX Runtime (int8 policy) + torch for WM/value.
FROM python:3.12-slim
ARG BUNDLE=artifacts/synth_clip
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf_cache MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install numpy pillow hydra-core omegaconf onnxruntime fastapi uvicorn python-multipart \
                transformers sentence-transformers open_clip_torch
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps -e .
COPY ${BUNDLE} /app/bundle
# Bake encoder weights into the image so the container starts offline.
RUN python -c "import json; m=json.load(open('/app/bundle/meta.json'))['cache_meta']; \
from sdlite.encoders import build_text_encoder, build_image_encoder; \
build_text_encoder(m['text_encoder']); build_image_encoder(m['image_encoder'])"
ENV SDLITE_BUNDLE=/app/bundle SDLITE_ONNX=/app/bundle/policy.int8.onnx
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "sdlite.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
