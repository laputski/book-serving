#!/bin/sh
# Линия Meridian, vLLM 0.36.0: одна карта NVIDIA L40S, Qwen3 8B в формате FP8.
# Веса заранее скопированы в /srv/models/hf, при запуске сеть не нужна.
set -e
: "${VLLM_API_KEY:?}"
IMAGE=vllm/vllm-openai@sha256:690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2

# --revision                       закрепляет веса, прошедшие проверку качества
# --max-model-len                  предел длины запроса вместе с ответом
# --max-num-seqs                   предел числа последовательностей в одном шаге
# --default-chat-template-kwargs   отключает рассуждения модели
docker run --rm --name meridian-voice --gpus all --ipc=host \
  --publish 127.0.0.1:8000:8000 \
  --volume /srv/models/hf:/root/.cache/huggingface \
  --volume vllm-cache:/root/.cache/vllm \
  --env VLLM_API_KEY --env HF_HUB_OFFLINE=1 --env DO_NOT_TRACK=1 \
  --entrypoint "" "$IMAGE" \
  vllm serve Qwen/Qwen3-8B-FP8 \
  --revision 220b46e3b2180893580a4454f21f22d3ebb187d3 \
  --served-model-name meridian-voice \
  --max-model-len 4096 \
  --max-num-seqs 16 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --disable-fastapi-docs \
  --host 0.0.0.0 \
  --port 8000
