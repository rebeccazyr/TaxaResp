#!/usr/bin/env bash
set -uo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

model="intfloat/multilingual-e5-large-instruct"
model_dir="together_intfloat_multilingual_e5_large_instruct"
run_stamp="$(date '+%Y%m%d_%H%M%S')"
run_log_dir="logs/together_role_embeddings_${run_stamp}"
mkdir -p "$run_log_dir"

inputs=(
  "outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000"
  "outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500"
  "outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5"
  "outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000"
  "outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500"
  "outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5"
)

pids=()
labels=()
for split_dir in "${inputs[@]}"; do
  dataset="$(basename "$(dirname "$split_dir")" | cut -d_ -f1)"
  split="$(basename "$split_dir")"
  label="${dataset}_${split}"
  out_dir="${split_dir}/${model_dir}"
  log_file="${run_log_dir}/${label}.log"
  mkdir -p "$out_dir"

  python scripts/embed_jsonl_texts_openai_parallel.py \
    --provider together \
    --input-jsonl "${split_dir}/stage1_task_node_role_descriptions.jsonl" \
    --ids-out "${out_dir}/role_description_embedding_ids.tsv" \
    --embeddings-out "${out_dir}/role_description_embeddings.npy" \
    --metrics-out "${out_dir}/role_description_embedding_metrics.json" \
    --model "$model" \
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
    >"$log_file" 2>&1 &

  pids+=("$!")
  labels+=("$label")
  printf 'started label=%s pid=%s log=%s\n' "$label" "$!" "$log_file"
done

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    printf 'completed label=%s pid=%s\n' "${labels[$i]}" "${pids[$i]}"
  else
    status=$?
    printf 'failed label=%s pid=%s status=%s\n' "${labels[$i]}" "${pids[$i]}" "$status" >&2
    failed=1
  fi
done

printf 'run_log_dir=%s\n' "$run_log_dir"
exit "$failed"
