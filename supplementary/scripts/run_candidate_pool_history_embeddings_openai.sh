#!/usr/bin/env bash
set -euo pipefail

mode="${1:---prepare-only}"
if [[ "${mode}" != "--prepare-only" && "${mode}" != "--run" && "${mode}" != "--validate-only" ]]; then
  echo "Usage: $0 [--prepare-only|--run|--validate-only]" >&2
  exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
kdd_root="${OPENTF_KDD_ROOT:-${repo_root}}"
output_dir="${repo_root}/outputs/candidate_pool_experiment/history_embeddings_openai_union"
prepare_script="${repo_root}/supplementary/scripts/prepare_candidate_pool_history_embedding_union.py"
embed_script="${kdd_root}/scripts/embed_jsonl_texts_openai_parallel.py"
dotenv_path="${kdd_root}/../.env.openai"

if [[ "${mode}" == "--validate-only" ]]; then
  exec "${python_bin}" "${prepare_script}" --output-dir "${output_dir}" --validate-only
fi

"${python_bin}" "${prepare_script}" --output-dir "${output_dir}"

if [[ "${mode}" == "--prepare-only" ]]; then
  exit 0
fi

if [[ -z "${OPENAI_API_KEY:-}" && ! -f "${dotenv_path}" ]]; then
  echo "No API credential was found. Export OPENAI_API_KEY or create ${dotenv_path}." >&2
  exit 2
fi
if [[ ! -f "${embed_script}" ]]; then
  echo "Existing embedding script not found: ${embed_script}" >&2
  exit 2
fi

runner=()
if command -v caffeinate >/dev/null 2>&1; then
  runner=(caffeinate -dimsu)
fi

(
  cd "${kdd_root}"
  "${runner[@]}" "${python_bin}" "${embed_script}" \
    --input-jsonl "${output_dir}/history_paper_texts.jsonl" \
    --ids-out "${output_dir}/history_paper_embedding_ids.tsv" \
    --embeddings-out "${output_dir}/history_paper_embeddings.npy" \
    --metrics-out "${output_dir}/history_paper_embedding_metrics.json" \
    --model text-embedding-3-small \
    --batch-size "${BATCH_SIZE:-128}" \
    --workers "${WORKERS:-8}" \
    --max-in-flight "${MAX_IN_FLIGHT:-16}" \
    --target-tpm "${TARGET_TPM:-900000}" \
    --target-rpm "${TARGET_RPM:-2500}" \
    --request-timeout "${REQUEST_TIMEOUT:-120}" \
    --normalize \
    --resume
)

"${python_bin}" "${prepare_script}" --output-dir "${output_dir}" --validate-only
