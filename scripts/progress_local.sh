#!/usr/bin/env bash
# D51: completed local requests per block (counts raw-response files).
cd "$(dirname "$0")/.."
for m in qwen3_14b_mlx_4bit_constrained_v3 gemma3_12b_mlx_4bit_final gpt_oss_20b_mlx_final; do
  printf "%-36s rev=%-5s djinni=%-5s poolsize=%-5s T0+sweep=%s\n" "$m" \
    "$(ls artifacts/raw_responses_revision 2>/dev/null | grep -c "^${m}__")" \
    "$(ls artifacts/raw_responses_djinni 2>/dev/null | grep -c "^${m}__")" \
    "$(ls artifacts/raw_responses_poolsize 2>/dev/null | grep -c "^${m}__")" \
    "$(ls artifacts/raw_responses | grep -cE "^${m}_t(00|03|07|10)__")"
done
pgrep -fl "08_run_source|10_run_meta" | sed 's/.*scripts\///' | cut -c1-90
