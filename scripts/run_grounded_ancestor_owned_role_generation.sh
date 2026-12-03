#!/usr/bin/env bash

# Generate GPT-5 mini role descriptions for the canonical DBLP and USPTO
# train/dev/test splits. The train splits intentionally stop after 2,000 tasks.
# Each generator is restart-safe because completion is tracked per task node.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${PROJECT_ROOT}/logs/role_generation_grounded_ancestor_owned"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_ROOT}"

if ! "${PYTHON_BIN}" -c "import openai" >/dev/null 2>&1; then
  echo "OpenAI Python package is unavailable in ${PYTHON_BIN}." >&2
  exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" ]] \
  && [[ ! -f "${PROJECT_ROOT}/.env.openai" ]] \
  && [[ ! -f "${PROJECT_ROOT}/../.env.openai" ]]; then
  echo "OPENAI_API_KEY is unavailable and no .env.openai file was found." >&2
  exit 1
fi

declare -a ACTIVE_PIDS=()

stop_children() {
  local pid
  for pid in "${ACTIVE_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap stop_children INT TERM

run_job() {
  local label="$1"
  shift
  local job_log="${LOG_DIR}/${label}.log"
  local started_at
  local finished_at
  local status

  started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "${started_at} status=started job=${label}" | tee -a "${job_log}"
  PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
    scripts/generate_stage1_task_node_role_descriptions.py "$@" \
    >>"${job_log}" 2>&1
  status=$?
  finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "${finished_at} status=finished job=${label} exit_code=${status}" \
    | tee -a "${job_log}"
  return "${status}"
}

wait_for_stage() {
  local stage="$1"
  shift
  local status=0
  local pid

  for pid in "$@"; do
    if ! wait "${pid}"; then
      status=1
    fi
  done
  ACTIVE_PIDS=()
  if [[ "${status}" -ne 0 ]]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) stage=${stage} status=failed"
    return 1
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) stage=${stage} status=complete"
}

DBLP_COMMON=(
  --taxonomy-domain dblp
  --node-scope expanded
  --expanded-node-policy minimal_tree
  --expanded-prompt-variant grounded_ancestor_owned
  --include-root-role
  --generate
  --backend openai
  --model gpt-5-mini
  --temperature 0
  --max-tokens 20000
  --progress-every 50
)

USPTO_COMMON=(
  --taxonomy-domain uspto
  --cpc-title-tsv data/raw/uspto_patentsview_2024/g_cpc_title.tsv
  --node-scope expanded
  --expanded-node-policy minimal_tree
  --expanded-prompt-variant grounded_ancestor_owned
  --include-root-role
  --generate
  --backend openai
  --model gpt-5-mini
  --temperature 0
  --max-tokens 8192
  --progress-every 50
)

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=started"

# Stage 1: run the first 2,000 training tasks for both datasets concurrently.
run_job dblp_train_2000 \
  --sample-jsonl \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_5000.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000 \
  --limit 2000 \
  --workers 32 \
  "${DBLP_COMMON[@]}" &
dblp_train_pid=$!

run_job uspto_train_2000 \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/train_5000.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000 \
  --limit 2000 \
  --workers 32 \
  "${USPTO_COMMON[@]}" &
uspto_train_pid=$!

ACTIVE_PIDS=("${dblp_train_pid}" "${uspto_train_pid}")
wait_for_stage train_2000 "${ACTIVE_PIDS[@]}" || exit 1

# Stage 2: keep the total concurrency at 64 across four complete eval splits.
run_job dblp_validation_500 \
  --sample-jsonl \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500 \
  --workers 16 \
  "${DBLP_COMMON[@]}" &
dblp_validation_pid=$!

run_job dblp_test_500 \
  --sample-jsonl \
  outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5 \
  --workers 16 \
  "${DBLP_COMMON[@]}" &
dblp_test_pid=$!

run_job uspto_validation_500 \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/test_2018_500.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500 \
  --workers 16 \
  "${USPTO_COMMON[@]}" &
uspto_validation_pid=$!

run_job uspto_test_500 \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/test_2019_500_hist_ge5.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5 \
  --workers 16 \
  "${USPTO_COMMON[@]}" &
uspto_test_pid=$!

ACTIVE_PIDS=(
  "${dblp_validation_pid}"
  "${dblp_test_pid}"
  "${uspto_validation_pid}"
  "${uspto_test_pid}"
)
wait_for_stage eval_500 "${ACTIVE_PIDS[@]}" || exit 1

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=complete"
