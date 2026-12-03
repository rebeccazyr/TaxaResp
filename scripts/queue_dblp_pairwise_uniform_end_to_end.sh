#!/usr/bin/env bash
set -euo pipefail

# Wait for a genuinely idle physical GPU, then run the DBLP pairwise-uniform
# pipeline. The stability window avoids selecting a temporarily idle GPU whose
# resident workload is about to resume.

python_bin="${PYTHON_BIN:-python3}"
poll_seconds="${GPU_POLL_SECONDS:-60}"
stable_checks_required="${GPU_STABLE_CHECKS:-5}"
max_used_mib="${GPU_MAX_USED_MIB:-5000}"
max_util_percent="${GPU_MAX_UTIL_PERCENT:-5}"
log_root="${QUEUE_LOG_ROOT:-logs/dblp_pairwise_uniform_end_to_end}"
status_file="$log_root/queue_status.tsv"
selected_file="$log_root/selected_gpu.tsv"
stage1_out=outputs/stage1_training/dblp_grounded_ancestor_owned_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13_pairwise_uniform
formal_summary=outputs/stage2_training/hierarchy_aware_boundary_pairwise_uniform_seed13/dblp/formal_test_fixed_threshold_topm20/summary.tsv

mkdir -p "$log_root"

if [[ -f "$formal_summary" ]]; then
  echo "[$(date -Is)] pairwise-uniform end-to-end output is already complete"
  exit 0
fi
if [[ -d "$stage1_out" ]] && find "$stage1_out" -mindepth 1 -print -quit | grep -q .; then
  echo "refusing to overwrite incomplete Stage-1 output: $stage1_out" >&2
  exit 2
fi
if pgrep -af '[t]rain_stage1.py.*pairwise_uniform' >/dev/null; then
  echo "a pairwise-uniform Stage-1 process is already running" >&2
  exit 2
fi

declare -a stable_counts=(0 0 0 0)
printf "timestamp\tgpu_index\tmemory_used_mib\tmemory_total_mib\tutilization_percent\tstable_checks\n" >"$status_file"

while true; do
  selected_gpu=""
  selected_free=-1
  while IFS=',' read -r raw_index raw_used raw_total raw_util; do
    gpu_index="${raw_index//[[:space:]]/}"
    memory_used="${raw_used//[[:space:]]/}"
    memory_total="${raw_total//[[:space:]]/}"
    utilization="${raw_util//[[:space:]]/}"
    if (( memory_used <= max_used_mib && utilization <= max_util_percent )); then
      stable_counts[gpu_index]=$((stable_counts[gpu_index] + 1))
    else
      stable_counts[gpu_index]=0
    fi
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" \
      "$(date -Is)" \
      "$gpu_index" \
      "$memory_used" \
      "$memory_total" \
      "$utilization" \
      "${stable_counts[gpu_index]}" >>"$status_file"
    free_mib=$((memory_total - memory_used))
    if (( stable_counts[gpu_index] >= stable_checks_required && free_mib > selected_free )); then
      selected_gpu="$gpu_index"
      selected_free="$free_mib"
    fi
  done < <(
    nvidia-smi \
      --query-gpu=index,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader,nounits
  )

  if [[ -n "$selected_gpu" ]]; then
    read -r verify_used verify_util < <(
      nvidia-smi \
        --query-gpu=memory.used,utilization.gpu \
        --format=csv,noheader,nounits \
        -i "$selected_gpu" |
        tr -d ' ' |
        tr ',' ' '
    )
    if (( verify_used <= max_used_mib && verify_util <= max_util_percent )); then
      {
        printf "selected_at\tgpu_index\tmemory_used_mib\tutilization_percent\tstable_checks\n"
        printf "%s\t%s\t%s\t%s\t%s\n" \
          "$(date -Is)" \
          "$selected_gpu" \
          "$verify_used" \
          "$verify_util" \
          "${stable_counts[selected_gpu]}"
      } >"$selected_file"
      echo "[$(date -Is)] selected physical GPU $selected_gpu after ${stable_counts[selected_gpu]} stable checks"
      export CUDA_VISIBLE_DEVICES="$selected_gpu"
      export DEVICE=cuda
      export PYTHON_BIN="$python_bin"
      exec scripts/run_dblp_pairwise_uniform_end_to_end.sh
    fi
    stable_counts[selected_gpu]=0
  fi

  echo "[$(date -Is)] no genuinely idle GPU; polling again in ${poll_seconds}s"
  sleep "$poll_seconds"
done
