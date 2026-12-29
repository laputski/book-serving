#!/bin/sh
# The Meridian line: five request rates, each measured three times.
# Runs on a separate machine, the environment names the server and the model.
set -e
: "${HOST:?}" "${MODEL:?}"
OUT=results/$(date +%Y%m%d-%H%M)
mkdir -p "$OUT"

# --num-prompts   the rate multiplied by 600 seconds
# --seed          differs in every run so that prompts miss the prefix cache
# --goodput       the limits of one request in milliseconds
# --num-warmups   warm-up requests, left out of the results
for run in 1 2 3; do
  for rate in 4 1 6 3 2; do
    vllm bench serve \
      --host "$HOST" \
      --port 8000 \
      --model "$MODEL" \
      --dataset-name random \
      --random-input-len 1200 \
      --random-output-len 40 \
      --random-range-ratio 0.3 \
      --num-prompts $((rate * 600)) \
      --request-rate "$rate" \
      --burstiness 1.0 \
      --seed $((run * 100 + rate)) \
      --num-warmups 20 \
      --percentile-metrics ttft,tpot,itl,e2el \
      --metric-percentiles 50,95,99 \
      --goodput ttft:200 tpot:20 \
      --save-result \
      --save-detailed \
      --result-dir "$OUT" \
      --result-filename "rate-$rate-run-$run.json"
  done
done
