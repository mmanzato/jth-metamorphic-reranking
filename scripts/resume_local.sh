#!/usr/bin/env bash
# D51: (re)start ALL local-model work after a crash / power loss. Idempotent: every
# step skips requests already done (status ok/invalid_ranking + matching prompt hash +
# complete ranking file); only missing or transport-error requests are sent.
# Chains (run in parallel, as originally launched):
#   E1 : gpt_oss -> qwen -> gemma (repeat control, 500 queries)
#   per model: D48 queue (E4+E6, E2, E3) -> D49 Djinni -> D50 pool size
# Usage: scripts/resume_local.sh            one model at a time (default, low memory)
#        JTH_PARALLEL=1 scripts/resume_local.sh   all 4 chains at once (faster, ~41 GB)
# Refuses to start if a chain is already running.
set -u
cd "$(dirname "$0")/.."
LOG=artifacts/logs/revision; mkdir -p "$LOG"
if pgrep -f "run_revision_local.sh|08_run_source_condition.py|10_run_metamorphic_experiment.py|resume_chain" >/dev/null; then
  echo "Experiments already running -- not starting a second copy."; pgrep -fl "08_run_source|10_run_meta"; exit 1
fi
# remove temp files left by an interrupted atomic write
find artifacts/raw_responses* artifacts/rankings* -name ".*.tmp" -delete 2>/dev/null

chain_model() {  # $1 base key, $2 sweep temps
  scripts/run_revision_local.sh "$1" "$2"
  echo "=== $(date -u +%FT%TZ) START djinni $1"
  uv run python scripts/08_run_source_condition.py --which djinni --model "$1" --repeat-control-n 500 >> "$LOG/DJ_source_$1.log" 2>&1
  uv run python scripts/10_run_metamorphic_experiment.py --which djinni --model "$1" >> "$LOG/DJ_mrs_$1.log" 2>&1
  echo "=== $(date -u +%FT%TZ) START poolsize $1"
  uv run python scripts/08_run_source_condition.py --which poolsize --model "$1" --repeat-control-n 400 >> "$LOG/PS_source_$1.log" 2>&1
  uv run python scripts/10_run_metamorphic_experiment.py --which poolsize --model "$1" >> "$LOG/PS_mrs_$1.log" 2>&1
  echo "=== $(date -u +%FT%TZ) ALL DONE $1"
}
chain_e1() {
  for m in gpt_oss_20b_mlx_final qwen3_14b_mlx_4bit_constrained_v3 gemma3_12b_mlx_4bit_final; do
    echo "=== $(date -u +%FT%TZ) START E1 $m"
    uv run python scripts/08_run_source_condition.py --which final --model "$m" --repeat-control-n 500 >> "$LOG/E1_$m.log" 2>&1
  done
  echo "=== $(date -u +%FT%TZ) E1 DONE"
}
chain_e1_one() {
  echo "=== $(date -u +%FT%TZ) START E1 $1"
  uv run python scripts/08_run_source_condition.py --which final --model "$1" --repeat-control-n 500 >> "$LOG/E1_$1.log" 2>&1
}
chain_sequential() {  # D52 default: one model in memory at a time (~10-15 GB instead of ~41 GB)
  chain_e1_one gpt_oss_20b_mlx_final;             chain_model gpt_oss_20b_mlx_final "t03 t07"
  chain_e1_one qwen3_14b_mlx_4bit_constrained_v3; chain_model qwen3_14b_mlx_4bit_constrained_v3 "t03 t10"
  chain_e1_one gemma3_12b_mlx_4bit_final;         chain_model gemma3_12b_mlx_4bit_final "t03 t07"
  echo "=== $(date -u +%FT%TZ) ALL LOCAL WORK DONE"
}
export -f chain_model chain_e1 chain_e1_one chain_sequential; export LOG
if [ "${JTH_PARALLEL:-0}" = "1" ]; then   # old mode: 4 chains at once (~41 GB GPU memory)
  nohup caffeinate -is bash -c 'chain_e1'                                                  >> "$LOG/resume_E1.log" 2>&1 &
  nohup caffeinate -is bash -c 'chain_model qwen3_14b_mlx_4bit_constrained_v3 "t03 t10"'  >> "$LOG/resume_qwen.log" 2>&1 &
  nohup caffeinate -is bash -c 'chain_model gemma3_12b_mlx_4bit_final "t03 t07"'           >> "$LOG/resume_gemma.log" 2>&1 &
  nohup caffeinate -is bash -c 'chain_model gpt_oss_20b_mlx_final "t03 t07"'               >> "$LOG/resume_gptoss.log" 2>&1 &
  echo "Started 4 parallel chains (logs: $LOG/resume_*.log)."
else
  nohup caffeinate -is bash -c 'chain_sequential' >> "$LOG/resume_sequential.log" 2>&1 &
  echo "Started 1 sequential chain, one model at a time (log: $LOG/resume_sequential.log)."
fi
echo "Progress: scripts/progress_local.sh"
