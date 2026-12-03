#!/usr/bin/env bash
set -euo pipefail

domain="${1:?usage: $0 <dblp|uspto> <physical-gpu-index>}"
physical_gpu="${2:?usage: $0 <dblp|uspto> <physical-gpu-index>}"
stage1_python="${STAGE1_PYTHON:-python3}"
log_dir="${STAGE1_ABLATION_LOG_DIR:-logs/stage1_grounded_ancestor_owned_ablations}"

case "$domain" in
  dblp|uspto) ;;
  *)
    echo "unsupported domain: $domain (expected dblp or uspto)" >&2
    exit 2
    ;;
esac

mkdir -p "$log_dir"

for ablation in no_mil no_citation_pu; do
  out_dir="outputs/stage1_training/${domain}_grounded_ancestor_owned_"
  out_dir+="gpt5mini_text_embedding3small_v7_global_b128_train3000_"
  out_dir+="seed13_ablation_${ablation}"
  train_log="${log_dir}/${domain}_${ablation}.log"

  if [[ -e "$out_dir" ]]; then
    echo "refusing to overwrite existing output: $out_dir" >&2
    exit 3
  fi

  echo \
    "starting domain=$domain ablation=$ablation physical_gpu=$physical_gpu" \
    "out_dir=$out_dir log=$train_log"
  CUDA_VISIBLE_DEVICES="$physical_gpu" \
    STAGE1_PYTHON="$stage1_python" \
    bash scripts/run_stage1_v7_grounded_ancestor_owned_ablation.sh \
      "$domain" "$ablation" \
      > "$train_log" 2>&1
  echo "completed domain=$domain ablation=$ablation"
done
