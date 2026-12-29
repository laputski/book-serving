#!/bin/sh
# The Helix node: one 24 GiB card, Qwen3 8B in the FP8 format.
set -e

# --revision                pins the weights the calculation was made for
# --max-model-len           a request together with its answer is limited to 8,192 tokens
# --max-num-seqs            the upper limit on sequences in one step
# --gpu-memory-utilization  is not set: one server occupies the card, and vLLM 0.36.0
#                           measures the free memory after warm-up
vllm serve Qwen/Qwen3-8B-FP8 \
  --revision 220b46e3b2180893580a4454f21f22d3ebb187d3 \
  --served-model-name helix-assistant \
  --max-model-len 8192 \
  --max-num-seqs 24 \
  --kv-cache-dtype auto \
  --host 127.0.0.1 \
  --port 8000
