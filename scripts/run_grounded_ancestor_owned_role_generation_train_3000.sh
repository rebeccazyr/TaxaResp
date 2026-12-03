#!/usr/bin/env bash

# Extend the canonical DBLP and USPTO grounded-ancestor-owned training role
# descriptions through the first 3,000 tasks. Existing task nodes are skipped,
# so a completed 2,000-task run resumes with only missing and newly added nodes.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_LIMIT="${TRAIN_LIMIT:-3000}"
WORKERS="${WORKERS:-32}"
LOG_DIR="${PROJECT_ROOT}/logs/role_generation_grounded_ancestor_owned"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_ROOT}"

if ! [[ "${TRAIN_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "TRAIN_LIMIT must be a positive integer, got: ${TRAIN_LIMIT}" >&2
  exit 1
fi

if ! [[ "${WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "WORKERS must be a positive integer, got: ${WORKERS}" >&2
  exit 1
fi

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

label_suffix="${TRAIN_LIMIT}"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=train_${label_suffix}_started"

run_job "dblp_train_${label_suffix}" \
  --sample-jsonl \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_5000.jsonl \
  --out-dir \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000 \
  --limit "${TRAIN_LIMIT}" \
  --workers "${WORKERS}" \
  "${DBLP_COMMON[@]}" &
dblp_train_pid=$!

run_job "uspto_train_${label_suffix}" \
  --sample-jsonl \
  outputs/uspto_role_temporal_splits_with_abstracts/train_5000.jsonl \
  --out-dir \
  outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000 \
  --limit "${TRAIN_LIMIT}" \
  --workers "${WORKERS}" \
  "${USPTO_COMMON[@]}" &
uspto_train_pid=$!

ACTIVE_PIDS=("${dblp_train_pid}" "${uspto_train_pid}")
status=0
for pid in "${ACTIVE_PIDS[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
ACTIVE_PIDS=()

if [[ "${status}" -ne 0 ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=train_${label_suffix}_failed"
  exit 1
fi

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=train_${label_suffix}_complete"
