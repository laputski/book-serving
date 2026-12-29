#!/bin/sh
# Один сценарий для двух узлов Orion: NODE_RANK=0 на головном узле, NODE_RANK=1 на втором.
set -eu

# Обмены идут через выделенную сеть. Имена интерфейса и адаптера показывают ip addr и ibstat.
export NCCL_SOCKET_IFNAME=eth1
export NCCL_IB_HCA=mlx5_0
# Только на время проверки: библиотека пишет в журнал выбранный транспорт.
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET

# Запросы принимает головной узел. Второй узел запускает только процессы карт.
if [ "$NODE_RANK" = 0 ]; then
  set -- --host 127.0.0.1 --port 8000
else
  set -- --headless
fi

vllm serve deepseek-ai/DeepSeek-V3.2 \
  --revision a7e62ac04ecb2c0a54d736dc46601c5606cf10a6 \
  --tokenizer-mode deepseek_v32 \
  --distributed-executor-backend mp \
  --nnodes 2 \
  --node-rank "$NODE_RANK" \
  --master-addr 192.0.2.10 \
  --master-port 29501 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --max-model-len 8192 \
  --max-num-seqs 128 \
  --kv-cache-dtype fp8 \
  "$@"
