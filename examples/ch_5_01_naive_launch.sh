#!/bin/sh
# Команда из быстрого старта, перенесённая на рабочий узел без изменений.
docker run --gpus all --ipc=host -p 8000:8000 \
  vllm/vllm-openai:latest Qwen/Qwen3-8B-FP8
