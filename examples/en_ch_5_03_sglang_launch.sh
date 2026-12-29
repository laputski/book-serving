#!/bin/sh
# The same task on SGLang 1.0.1: the same weights, limits and model name.
set -e
: "${MERIDIAN_API_KEY:?}"
IMAGE=lmsysorg/sglang@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850

# --context-length         limits a request together with its answer
# --max-running-requests   limits the number of requests running at once
# --enable-metrics         without it no metrics are published
docker run --rm --name meridian-voice --gpus all --ipc=host \
  --publish 127.0.0.1:30000:30000 \
  --volume /srv/models/hf:/root/.cache/huggingface \
  --env HF_HUB_OFFLINE=1 "$IMAGE" \
  python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B-FP8 \
  --revision 220b46e3b2180893580a4454f21f22d3ebb187d3 \
  --served-model-name meridian-voice \
  --context-length 4096 \
  --max-running-requests 16 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --api-key "$MERIDIAN_API_KEY" \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 30000
