#!/usr/bin/env bash
# D48 (JBCS revision): local-model run queue for ONE model family, in priority order
# E4+E6 (revision prompts) -> E2 (T=0, full design) -> E3 (temperature sweep, n=100).
# E1 (repeat control on 500 queries) is launched separately via scripts/08.
# Every step is resumable: completed requests are cache hits (prompt-hash checked).
#
# Usage: scripts/run_revision_local.sh <final_model_key> "<sweep temps, e.g. t03 t10>"
set -u
cd "$(dirname "$0")/.."
BASE="$1"; SWEEP="$2"
LOG=artifacts/logs/revision; mkdir -p "$LOG"
E3_IDS=artifacts/manifests/revision_E3_primary100_query_ids.json
E3_MRS=MR_JOB_ORDER,MR_SERIALIZATION,MR_JOB_FIELD_ORDER,MR_INSTRUCTION_PARAPHRASE
E3_Q=$(uv run python -c "import json;print(','.join(json.load(open('$E3_IDS'))['query_ids']))")

step() { echo "=== $(date -u +%FT%TZ) START $1"; shift; "$@"; echo "=== $(date -u +%FT%TZ) END rc=$?"; }

step "E4+E6 $BASE" uv run python scripts/10_run_metamorphic_experiment.py --which revision --model "$BASE" \
    > "$LOG/E4E6_$BASE.log" 2>&1
step "E2 source $BASE" uv run python scripts/08_run_source_condition.py --which final --model "${BASE}_t00" \
    --repeat-control-n 50 > "$LOG/E2_source_$BASE.log" 2>&1
step "E2 MRs $BASE" uv run python scripts/10_run_metamorphic_experiment.py --which final --model "${BASE}_t00" \
    > "$LOG/E2_mrs_$BASE.log" 2>&1
for T in $SWEEP; do
  step "E3 source $BASE $T" uv run python scripts/08_run_source_condition.py --which final --model "${BASE}_$T" \
      --only-queries "$E3_Q" --repeat-control-n 100 > "$LOG/E3_source_${BASE}_$T.log" 2>&1
  step "E3 MRs $BASE $T" uv run python scripts/10_run_metamorphic_experiment.py --which final --model "${BASE}_$T" \
      --only-queries-file "$E3_IDS" --only-mrs "$E3_MRS" > "$LOG/E3_mrs_${BASE}_$T.log" 2>&1
done
echo "=== $(date -u +%FT%TZ) QUEUE DONE $BASE"
