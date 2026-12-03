#!/usr/bin/env bash

# Encode every completed GPT-OSS-20B grounded role with two embedding models:
#   1. OpenAI text-embedding-3-small (split directory, 1,536 dimensions)
#   2. Together intfloat/multilingual-e5-large-instruct (model subdirectory,
#      1,024 dimensions)
#
# All outputs are normalized and restart-safe. The six OpenAI jobs share a
# 4.8M TPM target, while the six Together jobs use bounded concurrency without
# a client-side TPM/RPM cap.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="${PROJECT_ROOT}/logs/role_embeddings_gptoss20b_dual/${RUN_STAMP}"

cd "${PROJECT_ROOT}"
mkdir -p "${LOG_DIR}"

if ! "${PYTHON_BIN}" -c "import openai, together, numpy" >/dev/null 2>&1; then
  echo "Required Python packages (openai, together, numpy) are unavailable." >&2
  exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" ]] \
  && [[ ! -f "${PROJECT_ROOT}/.env.openai" ]] \
  && [[ ! -f "${PROJECT_ROOT}/../.env.openai" ]]; then
  echo "OPENAI_API_KEY is unavailable and no .env.openai file was found." >&2
  exit 1
fi

if [[ -z "${TOGETHER_API_KEY:-}" ]] \
  && [[ ! -f "${PROJECT_ROOT}/.env.together" ]] \
  && [[ ! -f "${PROJECT_ROOT}/../.env.together" ]]; then
  echo "TOGETHER_API_KEY is unavailable and no .env.together file was found." >&2
  exit 1
fi

SPLIT_DIRS=(
  "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000"
  "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500"
  "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5"
  "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000"
  "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500"
  "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5"
)

# Proportional allocations sum to 4.8M TPM and follow the observed role-text
# volume in the corresponding six splits.
OPENAI_TARGET_TPMS=(
  1677340
  279237
  270161
  1938017
  327902
  307343
)

declare -a ACTIVE_PIDS=()
declare -a ACTIVE_LABELS=()

stop_children() {
  local pid
  for pid in "${ACTIVE_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap stop_children INT TERM

run_openai_job() {
  local split_dir="$1"
  local target_tpm="$2"
  local label="$3"

  "${PYTHON_BIN}" scripts/embed_jsonl_texts_openai_parallel.py \
    --provider openai \
    --input-jsonl "${split_dir}/stage1_task_node_role_descriptions.jsonl" \
    --ids-out "${split_dir}/role_description_embedding_ids.tsv" \
    --embeddings-out "${split_dir}/role_description_embeddings.npy" \
    --metrics-out "${split_dir}/role_description_embedding_metrics.json" \
    --model text-embedding-3-small \
    --id-field id \
    --text-field role_description \
    --batch-size 128 \
    --workers 32 \
    --max-in-flight 64 \
    --target-tpm "${target_tpm}" \
    --target-rpm 1500 \
    --retry 12 \
    --retry-sleep 2 \
    --normalize \
    --resume \
    >"${LOG_DIR}/${label}.log" 2>&1
}

run_together_job() {
  local split_dir="$1"
  local label="$2"
  local out_dir="${split_dir}/together_intfloat_multilingual_e5_large_instruct"

  mkdir -p "${out_dir}"
  "${PYTHON_BIN}" scripts/embed_jsonl_texts_openai_parallel.py \
    --provider together \
    --input-jsonl "${split_dir}/stage1_task_node_role_descriptions.jsonl" \
    --ids-out "${out_dir}/role_description_embedding_ids.tsv" \
    --embeddings-out "${out_dir}/role_description_embeddings.npy" \
    --metrics-out "${out_dir}/role_description_embedding_metrics.json" \
    --model intfloat/multilingual-e5-large-instruct \
    --id-field id \
    --text-field role_description \
    --batch-size 128 \
    --workers 4 \
    --max-in-flight 8 \
    --target-tpm 0 \
    --target-rpm 0 \
    --retry 12 \
    --retry-sleep 2 \
    --normalize \
    --resume \
    >"${LOG_DIR}/${label}.log" 2>&1
}

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=started log_dir=${LOG_DIR}"

for i in "${!SPLIT_DIRS[@]}"; do
  split_dir="${SPLIT_DIRS[$i]}"
  domain="$(basename "$(dirname "${split_dir}")" | cut -d_ -f1)"
  split="$(basename "${split_dir}")"
  source_jsonl="${split_dir}/stage1_task_node_role_descriptions.jsonl"
  if [[ ! -s "${source_jsonl}" ]]; then
    echo "Missing or empty role input: ${source_jsonl}" >&2
    stop_children
    exit 1
  fi

  openai_label="openai_${domain}_${split}"
  run_openai_job \
    "${split_dir}" "${OPENAI_TARGET_TPMS[$i]}" "${openai_label}" &
  ACTIVE_PIDS+=("$!")
  ACTIVE_LABELS+=("${openai_label}")
  echo "started label=${openai_label} pid=$!"

  together_label="together_${domain}_${split}"
  run_together_job "${split_dir}" "${together_label}" &
  ACTIVE_PIDS+=("$!")
  ACTIVE_LABELS+=("${together_label}")
  echo "started label=${together_label} pid=$!"
done

status=0
for i in "${!ACTIVE_PIDS[@]}"; do
  pid="${ACTIVE_PIDS[$i]}"
  label="${ACTIVE_LABELS[$i]}"
  if wait "${pid}"; then
    echo "completed label=${label} pid=${pid}"
  else
    job_status=$?
    echo "failed label=${label} pid=${pid} status=${job_status}" >&2
    status=1
  fi
done
ACTIVE_PIDS=()
ACTIVE_LABELS=()

if [[ "${status}" -ne 0 ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=failed log_dir=${LOG_DIR}"
  exit 1
fi

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestration=complete log_dir=${LOG_DIR}"
