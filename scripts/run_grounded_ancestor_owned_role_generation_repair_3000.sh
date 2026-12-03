#!/usr/bin/env bash

# Repair missing grounded-ancestor-owned outputs after the concurrent evaluation
# run and the 3,000-task training extension finish. The final train invocation
# restores the train prompt/config metadata to the 3,000-task scope because the
# legacy all-split runner still uses a 2,000-task training limit.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_DIR="${PROJECT_ROOT}/logs/role_generation_grounded_ancestor_owned"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_ROOT}"

run_step() {
  local label="$1"
  shift
  local started_at
  local finished_at
  local status

  started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "${started_at} repair_step=${label} status=started"
  "$@"
  status=$?
  finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "${finished_at} repair_step=${label} status=finished exit_code=${status}"
  return "${status}"
}

for pass in 1 2; do
  run_step "train_3000_pass_${pass}" \
    /bin/bash scripts/run_grounded_ancestor_owned_role_generation_train_3000.sh
  run_step "eval_and_legacy_train_pass_${pass}" \
    /bin/bash scripts/run_grounded_ancestor_owned_role_generation.sh
done

run_step "train_3000_final_restore" \
  /bin/bash scripts/run_grounded_ancestor_owned_role_generation_train_3000.sh
