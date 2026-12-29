#!/bin/sh
# The quick-start command, moved to a production node unchanged.
docker run --gpus all --ipc=host -p 8000:8000 \
  vllm/vllm-openai:latest Qwen/Qwen3-8B-FP8
