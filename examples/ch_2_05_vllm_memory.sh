#!/bin/sh
# Узел Helix: одна карта на 24 ГиБ, модель Qwen3 8B в формате FP8.
set -e

# --revision                закрепляет файл весов, для которого выполнен расчёт
# --max-model-len           запрос вместе с ответом ограничен 8192 токенами
# --max-num-seqs            верхняя граница числа последовательностей в одном шаге
# --gpu-memory-utilization  не задан: карту занимает один сервер, и vLLM 0.36.0
#                           измеряет свободную память после прогрева
vllm serve Qwen/Qwen3-8B-FP8 \
  --revision 220b46e3b2180893580a4454f21f22d3ebb187d3 \
  --served-model-name helix-assistant \
  --max-model-len 8192 \
  --max-num-seqs 24 \
  --kv-cache-dtype auto \
  --host 127.0.0.1 \
  --port 8000
