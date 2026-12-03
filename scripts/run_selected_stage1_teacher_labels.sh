#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 <dblp|uspto> [max_papers]" >&2
  exit 2
fi

domain=$1
max_papers=${2:-3000}
python_bin=${TEACHER_PYTHON:-python}
device=${TEACHER_DEVICE:-cpu}
region_score_mode=${REGION_SCORE_MODE:-mean_all}
teacher_method=${TEACHER_METHOD:-}
start_paper=${TEACHER_START_PAPER:-1}

# Exact DP is Python-state-bound. Large BLAS/Torch thread pools only increase
# scheduler load during the small projector forward pass.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

if [[ -z "$teacher_method" ]]; then
  case "$domain" in
    dblp) teacher_method=exhaustive ;;
    uspto) teacher_method=dp ;;
    *)
      echo "unsupported domain: $domain (expected dblp or uspto)" >&2
      exit 2
      ;;
  esac
fi

case "$teacher_method" in
  exhaustive)
    teacher_runner=scripts/bruteforce_teacher_labels_train.py
    method_args=()
    ;;
  dp)
    teacher_runner=scripts/generate_dp_teacher_labels_train.py
    method_args=(--start-paper "$start_paper")
    ;;
  *)
    echo "unsupported TEACHER_METHOD: $teacher_method (expected exhaustive or dp)" >&2
    exit 2
    ;;
esac

case "$domain" in
  dblp)
    selection_json_default=outputs/stage1_validation_selection/dblp_grounded_gpt5mini_text3small_v7_train3000/selection.json
    sample_jsonl=outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl
    role_dir=outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000
    history_dir=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs
    history_author_papers=$history_dir/author_history_papers.tsv
    history_fos_weights=$history_dir/history_paper_fos_weights.tsv
    expert_profile_dir=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
    fos_map_tsv=../data/dblp/FieldsOfStudy.txt
    taxonomy_edges=../data/dblp/13.FieldOfStudyChildren.nt
    ;;
  uspto)
    selection_json_default=outputs/stage1_validation_selection/uspto_grounded_gpt5mini_text3small_v7_train3000/selection.json
    sample_jsonl=outputs/stage1_grounded_ancestor_owned_inputs/uspto/train_3000.jsonl
    role_dir=outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000
    history_dir=outputs/uspto_role_temporal_splits_with_abstracts/history_embeddings_openai
    history_author_papers=outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/author_history_papers.tsv
    history_fos_weights=outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/history_paper_fos_weights.tsv
    expert_profile_dir=outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs
    fos_map_tsv=$expert_profile_dir/cpc_node_map.tsv
    taxonomy_edges=$expert_profile_dir/cpc_taxonomy_edges.tsv
    ;;
  *)
    echo "unsupported domain: $domain (expected dblp or uspto)" >&2
    exit 2
    ;;
esac

selection_json=${STAGE1_SELECTION_JSON:-$selection_json_default}
if [[ ! -f "$selection_json" ]]; then
  echo "missing Stage-1 selection: $selection_json" >&2
  exit 2
fi

selected_checkpoint=$(
  "$python_bin" - "$selection_json" "$domain" <<'PY'
import json
import sys
from pathlib import Path

selection_path = Path(sys.argv[1])
domain = sys.argv[2]
selection = json.loads(selection_path.read_text(encoding="utf-8"))
if selection.get("dataset") != domain:
    raise SystemExit(
        f"selection dataset={selection.get('dataset')!r} does not match requested domain={domain!r}"
    )
checkpoint = str(selection.get("best_checkpoint") or "")
if not checkpoint:
    raise SystemExit(f"selection has no best_checkpoint: {selection_path}")
print(checkpoint)
PY
)

checkpoint=${STAGE1_CHECKPOINT:-$selected_checkpoint}
if [[ ! -f "$checkpoint" ]]; then
  cached_checkpoint=cache/stage1_grounded_ancestor_owned_validation_selected_checkpoints/$domain/$(basename "$selected_checkpoint")
  if [[ -f "$cached_checkpoint" ]]; then
    checkpoint=$cached_checkpoint
  else
    echo "missing selected Stage-1 checkpoint: $selected_checkpoint" >&2
    echo "missing cached Stage-1 checkpoint: $cached_checkpoint" >&2
    exit 2
  fi
fi

out_dir=${TEACHER_OUT_DIR:-outputs/oracle_cut_selected_stage1_grounded_gpt5mini_openai1536/$domain/train_3000/${teacher_method}_$region_score_mode}
mkdir -p "$out_dir"

exec "$python_bin" "$teacher_runner" \
  --sample-jsonl "$sample_jsonl" \
  --role-descriptions-jsonl "$role_dir/stage1_task_node_role_descriptions.jsonl" \
  --role-ids-tsv "$role_dir/role_description_embedding_ids.tsv" \
  --role-embeddings "$role_dir/role_description_embeddings.npy" \
  --history-author-papers-tsv "$history_author_papers" \
  --history-ids-tsv "$history_dir/history_paper_embedding_ids.tsv" \
  --history-embeddings "$history_dir/history_paper_embeddings.npy" \
  --history-paper-fos-weights-tsv "$history_fos_weights" \
  --expert-profile-dir "$expert_profile_dir" \
  --fos-map-tsv "$fos_map_tsv" \
  --taxonomy-edges "$taxonomy_edges" \
  --stage1-checkpoint "$checkpoint" \
  --device "$device" \
  --node-weight-mode max_weighted \
  --region-score-mode "$region_score_mode" \
  --max-papers "$max_papers" \
  "${method_args[@]}" \
  --out-dir "$out_dir"
