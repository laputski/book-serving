#!/bin/sh
# The same task on llama.cpp b13793, but with Q8_0 weights in a GGUF file.
# The program comes from the release archive, there is no container.
set -e
MODEL=/srv/models/Qwen3-8B-Q8_0.gguf
echo "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6  $MODEL" | sha256sum -c -

# --ctx-size       the shared context: 16 slots of 4,096 tokens
# --parallel       the number of slots, that is, of simultaneous requests
# --n-gpu-layers   every layer goes into the memory of the accelerator
# --reasoning      turns the reasoning of the model off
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
