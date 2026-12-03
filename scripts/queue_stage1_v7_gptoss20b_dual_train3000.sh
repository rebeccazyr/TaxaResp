#!/usr/bin/env bash

# Queue four GPT-OSS-20B Stage-1 runs without overlapping an existing
# train_stage1.py process:
#   GPU 2: DBLP OpenAI -> DBLP E5
#   GPU 1: USPTO OpenAI -> USPTO E5
#
# Set STAGE1_SKIP_USPTO=1 to queue only the two DBLP embedding-space runs.
#
# The queue first requires a stable idle interval, runs the requested
# zero-epoch CPU preflights, requires another stable idle interval, and only
# then starts the enabled domain chains.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNNER="${PROJECT_ROOT}/scripts/run_stage1_v7_gptoss20b_grounded_train3000.sh"
STAGE1_PYTHON="${STAGE1_PYTHON:-python3}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-10}"
STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE:-8}"
STAGE1_GPU_DBLP="${STAGE1_GPU_DBLP:-2}"
STAGE1_GPU_USPTO="${STAGE1_GPU_USPTO:-1}"
STAGE1_SKIP_USPTO="${STAGE1_SKIP_USPTO:-0}"
STAGE1_IDLE_STABLE_SECONDS="${STAGE1_IDLE_STABLE_SECONDS:-300}"
STAGE1_POLL_SECONDS="${STAGE1_POLL_SECONDS:-30}"
RUN_STAMP="${STAGE1_RUN_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_DIR="${PROJECT_ROOT}/logs/stage1_queue_gptoss20b_dual_train3000/${RUN_STAMP}"
STATUS_TSV="${LOG_DIR}/status.tsv"

cd "${PROJECT_ROOT}"
mkdir -p "${LOG_DIR}" cache

exec 9>"${PROJECT_ROOT}/cache/stage1_queue_gptoss20b_dual_train3000.lock"
if ! flock -n 9; then
  echo "Another GPT-OSS-20B dual Stage-1 queue already holds the lock." >&2
  exit 3
fi

printf 'timestamp_utc\tstate\tdomain\tembedding\tgpu\tdetail\n' >"${STATUS_TSV}"

record_status() {
  local state="$1"
  local domain="${2:--}"
  local embedding="${3:--}"
  local gpu="${4:--}"
  local detail="${5:--}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    "${state}" "${domain}" "${embedding}" "${gpu}" "${detail}" \
    | tee -a "${STATUS_TSV}"
}

output_dir_for() {
  local domain="$1"
  local embedding="$2"
  local embedding_label
  if [[ "${embedding}" == "openai" ]]; then
    embedding_label="text_embedding3small"
  else
    embedding_label="multilingual_e5_large_instruct"
  fi
  printf 'outputs/stage1_training/%s_grounded_ancestor_owned_gptoss20b_%s_v7_global_b128_train3000_seed13\n' \
    "${domain}" "${embedding_label}"
}

wait_for_stage1_idle() {
  local stable_seconds=0
  local last_report=-1
  record_status "waiting_for_stage1_idle"
  while (( stable_seconds < STAGE1_IDLE_STABLE_SECONDS )); do
    if pgrep -f '[t]rain_stage1.py' >/dev/null 2>&1; then
      if (( stable_seconds != 0 )); then
        record_status "idle_timer_reset" "-" "-" "-" "another_train_stage1_process_detected"
      fi
      stable_seconds=0
    else
      stable_seconds=$((stable_seconds + STAGE1_POLL_SECONDS))
      if (( stable_seconds / 120 != last_report )); then
        last_report=$((stable_seconds / 120))
        record_status "idle_progress" "-" "-" "-" "${stable_seconds}/${STAGE1_IDLE_STABLE_SECONDS}_seconds"
      fi
    fi
    if (( stable_seconds < STAGE1_IDLE_STABLE_SECONDS )); then
      sleep "${STAGE1_POLL_SECONDS}"
    fi
  done
  record_status "stage1_idle_confirmed" "-" "-" "-" "${stable_seconds}_seconds"
}

run_preflight() {
  local domain="$1"
  local embedding="$2"
  local preflight_dir="cache/stage1_preflight/gptoss20b_${domain}_${embedding}_${RUN_STAMP}"
  local log_file="${LOG_DIR}/preflight_${domain}_${embedding}.log"
  record_status "preflight_started" "${domain}" "${embedding}" "cpu" "${log_file}"
  if STAGE1_PYTHON="${STAGE1_PYTHON}" \
    STAGE1_EPOCHS=0 \
    STAGE1_DEVICE=cpu \
    STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE}" \
    STAGE1_OUT_DIR="${preflight_dir}" \
    "${RUNNER}" "${domain}" "${embedding}" >"${log_file}" 2>&1; then
    record_status "preflight_completed" "${domain}" "${embedding}" "cpu" "${preflight_dir}"
    return 0
  else
    local status=$?
    record_status "preflight_failed" "${domain}" "${embedding}" "cpu" "exit_${status}"
    return "${status}"
  fi
}

run_training_chain() {
  local domain="$1"
  local gpu="$2"
  local embedding
  local out_dir
  local log_file
  local status

  for embedding in openai e5; do
    out_dir="$(output_dir_for "${domain}" "${embedding}")"
    log_file="${LOG_DIR}/train_${domain}_${embedding}.log"
    if [[ -s "${out_dir}/summary.json" ]]; then
      record_status "training_skipped_complete" "${domain}" "${embedding}" "${gpu}" "${out_dir}"
      continue
    fi
    if [[ -d "${out_dir}" ]] && find "${out_dir}" -mindepth 1 -print -quit | grep -q .; then
      record_status "training_blocked_partial_output" "${domain}" "${embedding}" "${gpu}" "${out_dir}"
      return 4
    fi

    record_status "training_started" "${domain}" "${embedding}" "${gpu}" "${log_file}"
    CUDA_VISIBLE_DEVICES="${gpu}" \
    STAGE1_PYTHON="${STAGE1_PYTHON}" \
    STAGE1_EPOCHS="${STAGE1_EPOCHS}" \
    STAGE1_DEVICE=cuda \
    STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE}" \
    STAGE1_OUT_DIR="${out_dir}" \
    "${RUNNER}" "${domain}" "${embedding}" >"${log_file}" 2>&1
    status=$?
    if [[ "${status}" -ne 0 ]]; then
      record_status "training_failed" "${domain}" "${embedding}" "${gpu}" "exit_${status}"
      return "${status}"
    fi
    if [[ ! -s "${out_dir}/summary.json" ]]; then
      record_status "training_failed_missing_summary" "${domain}" "${embedding}" "${gpu}" "${out_dir}"
      return 5
    fi
    record_status "training_completed" "${domain}" "${embedding}" "${gpu}" "${out_dir}"
  done
}

record_status "queue_started" "-" "-" "-" "${LOG_DIR}"
if [[ "${STAGE1_SKIP_USPTO}" == "1" ]]; then
  record_status "queue_scope" "dblp" "openai_then_e5" "${STAGE1_GPU_DBLP}" "uspto_disabled"
else
  record_status "queue_scope" "dblp_and_uspto" "openai_then_e5" "${STAGE1_GPU_DBLP},${STAGE1_GPU_USPTO}" "all_domains_enabled"
fi

required_files=(
  "${RUNNER}"
  "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/stage1_task_node_role_descriptions.jsonl"
  "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/role_description_embeddings.npy"
  "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/together_intfloat_multilingual_e5_large_instruct/role_description_embeddings.npy"
  "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/stage1_task_node_role_descriptions.jsonl"
  "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/role_description_embeddings.npy"
  "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/together_intfloat_multilingual_e5_large_instruct/role_description_embeddings.npy"
  "outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp/history_paper_embeddings.npy"
  "outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/uspto/history_paper_embeddings.npy"
)
for required_file in "${required_files[@]}"; do
  if [[ ! -s "${required_file}" ]]; then
    record_status "queue_failed_missing_input" "-" "-" "-" "${required_file}"
    exit 2
  fi
done

wait_for_stage1_idle

preflight_domains=(dblp)
if [[ "${STAGE1_SKIP_USPTO}" != "1" ]]; then
  preflight_domains+=(uspto)
else
  record_status "domain_disabled" "uspto" "openai_and_e5" "${STAGE1_GPU_USPTO}" "STAGE1_SKIP_USPTO=1"
fi

for domain in "${preflight_domains[@]}"; do
  for embedding in openai e5; do
    if ! run_preflight "${domain}" "${embedding}"; then
      record_status "queue_failed_preflight"
      exit 6
    fi
  done
done

wait_for_stage1_idle

run_training_chain dblp "${STAGE1_GPU_DBLP}" &
dblp_pid=$!
record_status "chain_started" "dblp" "openai_then_e5" "${STAGE1_GPU_DBLP}" "pid_${dblp_pid}"

uspto_pid=""
if [[ "${STAGE1_SKIP_USPTO}" != "1" ]]; then
  run_training_chain uspto "${STAGE1_GPU_USPTO}" &
  uspto_pid=$!
  record_status "chain_started" "uspto" "openai_then_e5" "${STAGE1_GPU_USPTO}" "pid_${uspto_pid}"
fi

queue_status=0
if ! wait "${dblp_pid}"; then
  queue_status=1
fi
if [[ -n "${uspto_pid}" ]] && ! wait "${uspto_pid}"; then
  queue_status=1
fi

if [[ "${queue_status}" -ne 0 ]]; then
  record_status "queue_failed"
  exit 1
fi

record_status "queue_completed"
