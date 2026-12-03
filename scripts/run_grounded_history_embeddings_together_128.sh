#!/usr/bin/env bash
set -uo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

model="intfloat/multilingual-e5-large-instruct"
out_root="outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct"
run_stamp="$(date '+%Y%m%d_%H%M%S')"
run_log_dir="logs/together_history_embeddings_${run_stamp}"
mkdir -p "$run_log_dir"

pids=()
labels=()
for domain in dblp uspto; do
  domain_dir="${out_root}/${domain}"
  log_file="${run_log_dir}/${domain}.log"
  python scripts/embed_jsonl_texts_openai_parallel.py \
    --provider together \
    --input-jsonl "${domain_dir}/history_paper_texts.jsonl" \
    --ids-out "${domain_dir}/history_paper_embedding_ids.tsv" \
    --embeddings-out "${domain_dir}/history_paper_embeddings.npy" \
    --metrics-out "${domain_dir}/history_paper_embedding_metrics.json" \
    --model "$model" \
    --id-field id \
    --text-field text \
    --batch-size 128 \
    --workers 64 \
    --max-in-flight 128 \
    --target-tpm 0 \
    --target-rpm 0 \
    --retry 12 \
    --retry-sleep 2 \
    --normalize \
    --resume \
    >"$log_file" 2>&1 &
  pids+=("$!")
  labels+=("$domain")
  printf 'started domain=%s pid=%s workers=64 log=%s\n' "$domain" "$!" "$log_file"
done

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    printf 'completed domain=%s pid=%s\n' "${labels[$i]}" "${pids[$i]}"
  else
    status=$?
    printf 'failed domain=%s pid=%s status=%s\n' \
      "${labels[$i]}" "${pids[$i]}" "$status" >&2
    failed=1
  fi
done

printf 'run_log_dir=%s\n' "$run_log_dir"
exit "$failed"
