#!/bin/sh
# The Meridian line, vLLM 0.36.0: one NVIDIA L40S card, Qwen3 8B in the FP8 format.
# The weights are in /srv/models/hf beforehand, the launch needs no network.
set -e
: "${VLLM_API_KEY:?}"
IMAGE=vllm/vllm-openai@sha256:690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2

# --revision                       pins the weights that passed the quality check
# --max-model-len                  limits a request together with its answer
# --max-num-seqs                   limits the number of sequences in one step
# --default-chat-template-kwargs   turns the reasoning of the model off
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
