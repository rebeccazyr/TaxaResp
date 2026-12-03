#!/usr/bin/env bash

# Generate grounded-ancestor-owned GPT-OSS 20B roles for the canonical
# DBLP and USPTO train/dev/test splits. All six jobs run together, with
# worker allocations summing to exactly 128 concurrent API calls:
#   32 + 32 + 16 + 16 + 16 + 16 = 128.
# Every output is restart-safe at task-node granularity.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${PROJECT_ROOT}/logs/role_generation_gptoss20b_grounded_ancestor_owned"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_ROOT}"

if ! "${PYTHON_BIN}" -c "import together" >/dev/null 2>&1; then
  echo "Together Python package is unavailable in ${PYTHON_BIN}." >&2
  exit 1
fi

if [[ -z "${TOGETHER_API_KEY:-}" ]] \
  && [[ ! -f "${PROJECT_ROOT}/.env.together" ]] \
  && [[ ! -f "${PROJECT_ROOT}/../.env.together" ]]; then
  echo "TOGETHER_API_KEY is unavailable and no .env.together file was found." >&2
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

DBLP_COMMON=(
  --taxonomy-domain dblp
  --node-scope expanded
  --expanded-node-policy minimal_tree
  --expanded-prompt-variant grounded_ancestor_owned
  --include-root-role
  --generate
  --backend together
  --model openai/gpt-oss-20b
  --temperature 0
  --reasoning-effort low
  --max-tokens 20000
  --retry 8
  --retry-sleep 3
  --progress-every 20
)

USPTO_COMMON=(
  --taxonomy-domain uspto
  --cpc-title-tsv data/raw/uspto_patentsview_2024/g_cpc_title.tsv
  --node-scope expanded
  --expanded-node-policy minimal_tree
  --expanded-prompt-variant grounded_ancestor_owned
  --include-root-role
  --generate
  --backend together
  --model openai/gpt-oss-20b
  --temperature 0
  --reasoning-effort low
  --max-tokens 12000
  --retry 8
  --retry-sleep 3
  --progress-every 20
)

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=started total_workers=128"

run_job dblp_train_3000 \
  --sample-jsonl \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_5000.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000 \
  --limit 3000 \
  --workers 32 \
  "${DBLP_COMMON[@]}" &
ACTIVE_PIDS+=("$!")

run_job uspto_train_3000 \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/train_5000.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000 \
  --limit 3000 \
  --workers 32 \
  "${USPTO_COMMON[@]}" &
ACTIVE_PIDS+=("$!")

run_job dblp_validation_500 \
  --sample-jsonl \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500 \
  --workers 16 \
  "${DBLP_COMMON[@]}" &
ACTIVE_PIDS+=("$!")

run_job dblp_test_500 \
  --sample-jsonl \
  outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5 \
  --workers 16 \
  "${DBLP_COMMON[@]}" &
ACTIVE_PIDS+=("$!")

run_job uspto_validation_500 \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/test_2018_500.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500 \
  --workers 16 \
  "${USPTO_COMMON[@]}" &
ACTIVE_PIDS+=("$!")

run_job uspto_test_500 \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/test_2019_500_hist_ge5.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5 \
  --workers 16 \
  "${USPTO_COMMON[@]}" &
ACTIVE_PIDS+=("$!")

status=0
for pid in "${ACTIVE_PIDS[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
ACTIVE_PIDS=()

if [[ "${status}" -ne 0 ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=failed total_workers=128"
  exit 1
fi

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=complete total_workers=128"
