#!/bin/sh
# Та же задача на llama.cpp b13793, но с весами Q8_0 в файле GGUF.
# Программа взята из архива выпуска, контейнера нет.
set -e
MODEL=/srv/models/Qwen3-8B-Q8_0.gguf
echo "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6  $MODEL" | sha256sum -c -

# --ctx-size       общий контекст: 16 мест по 4 096 токенов
# --parallel       число мест, то есть одновременных запросов
# --n-gpu-layers   все слои размещаются в памяти ускорителя
# --reasoning      отключает рассуждения модели
exec /opt/llama-b13793/llama-server \
  --model "$MODEL" \
  --alias meridian-voice \
  --ctx-size 65536 \
  --parallel 16 \
  --n-gpu-layers all \
  --reasoning off \
  --api-key-file /etc/meridian/llama-keys \
  --metrics \
  --no-slots \
  --no-ui \
  --offline \
  --host 127.0.0.1 \
  --port 8080
