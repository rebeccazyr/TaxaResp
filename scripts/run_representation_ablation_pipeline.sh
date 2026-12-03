#!/usr/bin/env bash
set -euo pipefail

# Reproduce one DBLP Table-4 representation ablation while keeping candidate
# pools, temporal cutoffs, Stage-2 architecture, and evaluation protocols
# fixed. Shared whole-task role preserves every node/tree field and changes only
# the role embedding matrix. The raw_cosine variant intentionally bypasses
# Stage-1 training and projection, using the original normalized role/history
# embeddings end to end.

variant="${1:?usage: $0 <shared_whole_task_role|global_profile|concept_labels|raw_cosine> [phase_csv]}"
phases="${2:-${ABLATION_PHASES:-prepare,train,select,teacher,stage2,tune,test,metrics}}"
python_bin="${ABLATION_PYTHON:-python}"
device="${ABLATION_DEVICE:-auto}"

case "$variant" in
  concept_labels)
    role_root=outputs/dblp_role_descriptions_gpt5mini_concept_labels
    profile_mode=node_conditioned
    score_space=projected_cosine
    ;;
  shared_whole_task_role)
    role_root=outputs/dblp_role_descriptions_gpt5mini_shared_whole_task_role
    profile_mode=node_conditioned
    score_space=projected_cosine
    ;;
  global_profile)
    role_root=outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned
    profile_mode=global
    score_space=projected_cosine
    ;;
  raw_cosine)
    role_root=outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned
    profile_mode=node_conditioned
    score_space=raw_cosine
    ;;
  *)
    echo "unknown variant: $variant" >&2
    exit 2
    ;;
esac

root=outputs/representation_ablations/$variant
case "$variant" in
  concept_labels)
    stage1_dir=outputs/stage1_training/dblp_concept_labels_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13
    ;;
  shared_whole_task_role)
    stage1_dir=outputs/stage1_training/dblp_grounded_ancestor_owned_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13_ablation_shared_whole_task_role
    ;;
  global_profile)
    stage1_dir=outputs/stage1_training/dblp_grounded_ancestor_owned_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13_ablation_global_profile
    ;;
  raw_cosine)
    stage1_dir=$root/no_stage1_checkpoint
    ;;
esac
selection_dir=$root/stage1_validation_selection
teacher_dir=$root/teacher_train_3000
stage2_dir=$root/stage2_hybrid_tree_clean_seed13
threshold_dir=$root/validation_threshold_topm20
test_dir=$root/formal_test_2019_topm20
prediction_dir=$root/prediction_files
log_dir=logs/representation_ablations/$variant
mkdir -p "$root" "$log_dir"

train_sample=outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl
dev_sample=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl
test_sample=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl
train_history=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs
dev_history=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs
test_history=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embeddings_openai
test_history_inputs=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs
taxonomy=../data/dblp/13.FieldOfStudyChildren.nt
fos_map=../data/dblp/FieldsOfStudy.txt
train_profiles=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
test_profiles=outputs/expert_profile_cutoffs/pre_2019_for_test_2019_2020

has_phase() {
  [[ ",$phases," == *",$1,"* ]]
}

selected_checkpoint() {
  if [[ "$score_space" == raw_cosine ]]; then
    printf '\n'
    return
  fi
  "$python_bin" - "$selection_dir/selection.json" <<'PY'
import json
import sys
from pathlib import Path
row = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(row["best_checkpoint"])
PY
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "missing_required_path: $1" >&2
    exit 2
  fi
}

if has_phase prepare && [[ "$variant" == shared_whole_task_role ]]; then
  if [[ -f "$role_root/shared_whole_task_role_manifest.json" ]]; then
    echo "skip_complete_shared_role_inputs=$role_root"
  else
    "$python_bin" scripts/build_shared_whole_task_role_inputs.py \
      --out-root "$role_root" \
      >"$log_dir/shared_role_inputs.log" 2>&1
  fi
fi

if [[ "$variant" == shared_whole_task_role ]]; then
  require_file "$role_root/shared_whole_task_role_manifest.json"
fi

if has_phase train && [[ "$score_space" == projected_cosine ]]; then
  if [[ -e "$stage1_dir" ]]; then
    require_file "$stage1_dir/summary.json"
  else
    STAGE1_PYTHON="$python_bin" \
    STAGE1_DEVICE="$device" \
    STAGE1_EXPERT_PROFILE_MODE="$profile_mode" \
    STAGE1_ROLE_DIR="$role_root/train_5000" \
    STAGE1_OUT_DIR="$stage1_dir" \
      scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh dblp \
      >"$log_dir/stage1_train.log" 2>&1
  fi
fi

if has_phase select && [[ "$score_space" == projected_cosine ]]; then
  if [[ -f "$selection_dir/selection.json" ]]; then
    echo "skip_complete_selection=$selection_dir"
  else
    mkdir -p "$selection_dir"
    "$python_bin" scripts/select_stage1_projector_on_validation.py \
      --dataset dblp \
      --checkpoint-dir "$stage1_dir/checkpoints" \
      --sample-jsonl "$dev_sample" \
      --candidate-pool-sample-jsonl "$dev_sample" \
      --role-descriptions-jsonl "$role_root/validation_2018_500/stage1_task_node_role_descriptions.jsonl" \
      --role-ids-tsv "$role_root/validation_2018_500/role_description_embedding_ids.tsv" \
      --role-embeddings "$role_root/validation_2018_500/role_description_embeddings.npy" \
      --history-author-papers-tsv "$dev_history/author_history_papers.tsv" \
      --history-ids-tsv "$dev_history/history_paper_embedding_ids.tsv" \
      --history-embeddings "$dev_history/history_paper_embeddings.npy" \
      --history-paper-node-weights-tsv "$dev_history/history_paper_fos_weights.tsv" \
      --fos-map-tsv "$fos_map" \
      --taxonomy-edges "$taxonomy" \
      --m-grid 1,3,5,10,20,50 \
      --selection-m-grid 1,3,5,10 \
      --expert-profile-mode "$profile_mode" \
      --device "$device" \
      --out-dir "$selection_dir" \
      >"$log_dir/stage1_selection.log" 2>&1
  fi
fi

if has_phase teacher; then
  if [[ -f "$teacher_dir/run_config.json" ]]; then
    echo "skip_complete_teacher=$teacher_dir"
  else
    checkpoint=$(selected_checkpoint)
    mkdir -p "$teacher_dir"
    "$python_bin" scripts/bruteforce_teacher_labels_train.py \
      --sample-jsonl "$train_sample" \
      --role-descriptions-jsonl "$role_root/train_5000/stage1_task_node_role_descriptions.jsonl" \
      --role-ids-tsv "$role_root/train_5000/role_description_embedding_ids.tsv" \
      --role-embeddings "$role_root/train_5000/role_description_embeddings.npy" \
      --history-author-papers-tsv "$train_history/author_history_papers.tsv" \
      --history-ids-tsv "$train_history/history_paper_embedding_ids.tsv" \
      --history-embeddings "$train_history/history_paper_embeddings.npy" \
      --history-paper-fos-weights-tsv "$train_history/history_paper_fos_weights.tsv" \
      --expert-profile-dir "$train_profiles" \
      --fos-map-tsv "$fos_map" \
      --taxonomy-edges "$taxonomy" \
      --device cpu \
      --node-weight-mode max_weighted \
      --expert-profile-mode "$profile_mode" \
      --region-score-mode mean_all \
      --max-papers 3000 \
      --out-dir "$teacher_dir" \
      --stage1-checkpoint "$checkpoint" \
      >"$log_dir/teacher_train_3000.log" 2>&1
  fi
fi

if has_phase stage2; then
  if [[ -f "$stage2_dir/best_model.pt" ]]; then
    echo "skip_complete_stage2=$stage2_dir"
  else
    mkdir -p "$stage2_dir"
    "$python_bin" scripts/train_stage2_cut_classifier.py \
      --role-descriptions-jsonl "$role_root/train_5000/stage1_task_node_role_descriptions.jsonl" \
      --role-ids-tsv "$role_root/train_5000/role_description_embedding_ids.tsv" \
      --role-embeddings "$role_root/train_5000/role_description_embeddings.npy" \
      --edge-labels-tsv "$teacher_dir/edge_labels.tsv" \
      --model-type hybrid_tree_clean \
      --hidden-dim 256 \
      --tree-passes 2 \
      --dropout 0.1 \
      --lr 0.001 \
      --weight-decay 0.0001 \
      --batch-size 128 \
      --epochs 10 \
      --dev-frac 0.15 \
      --seed 13 \
      --device "$device" \
      --threshold 0.5 \
      --count-loss-weight 0 \
      --out-dir "$stage2_dir" \
      >"$log_dir/stage2_train.log" 2>&1
  fi
fi

if has_phase tune; then
  if [[ -f "$threshold_dir/best_threshold.json" ]]; then
    echo "skip_complete_threshold=$threshold_dir"
  else
    checkpoint=$(selected_checkpoint)
    mkdir -p "$threshold_dir"
    "$python_bin" scripts/tune_stage2_v7_cut_threshold.py \
      --sample-jsonl "$dev_sample" \
      --role-descriptions-jsonl "$role_root/validation_2018_500/stage1_task_node_role_descriptions.jsonl" \
      --role-ids-tsv "$role_root/validation_2018_500/role_description_embedding_ids.tsv" \
      --role-embeddings "$role_root/validation_2018_500/role_description_embeddings.npy" \
      --history-author-papers-tsv "$dev_history/author_history_papers.tsv" \
      --history-ids-tsv "$dev_history/history_paper_embedding_ids.tsv" \
      --history-embeddings "$dev_history/history_paper_embeddings.npy" \
      --history-paper-fos-weights-tsv "$dev_history/history_paper_fos_weights.tsv" \
      --expert-profile-dir "$train_profiles" \
      --fos-map-tsv "$fos_map" \
      --taxonomy-edges "$taxonomy" \
      --model-dirs "$stage2_dir" \
      --stage1-checkpoint "$checkpoint" \
      --score-space "$score_space" \
      --expert-profile-mode "$profile_mode" \
      --candidate-top-m 20 \
      --selection-metric macro_f1_dedup \
      --batch-size 256 \
      --device "$device" \
      --out-dir "$threshold_dir" \
      >"$log_dir/threshold_selection.log" 2>&1
  fi
fi

if has_phase test; then
  if [[ -f "$test_dir/native_size_predictions.jsonl" ]]; then
    echo "skip_complete_test=$test_dir"
  else
    checkpoint=$(selected_checkpoint)
    threshold=$(
      "$python_bin" - "$threshold_dir/best_threshold.json" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["best_threshold"])
PY
    )
    mkdir -p "$test_dir"
    "$python_bin" scripts/evaluate_stage2_cut_classifier_official.py \
      --split-label formal_test_2019_500 \
      --sample-jsonl "$test_sample" \
      --role-descriptions-jsonl "$role_root/test_2019_500_hist_ge5/stage1_task_node_role_descriptions.jsonl" \
      --role-ids-tsv "$role_root/test_2019_500_hist_ge5/role_description_embedding_ids.tsv" \
      --role-embeddings "$role_root/test_2019_500_hist_ge5/role_description_embeddings.npy" \
      --history-author-papers-tsv "$test_history_inputs/author_history_papers.tsv" \
      --history-ids-tsv "$test_history/history_paper_embedding_ids.tsv" \
      --history-embeddings "$test_history/history_paper_embeddings.npy" \
      --history-paper-fos-weights-tsv "$test_history_inputs/history_paper_fos_weights.tsv" \
      --expert-profile-dir "$test_profiles" \
      --fos-map-tsv "$fos_map" \
      --taxonomy-edges "$taxonomy" \
      --model-dir "$stage2_dir" \
      --stage1-checkpoint "$checkpoint" \
      --score-space "$score_space" \
      --expert-profile-mode "$profile_mode" \
      --threshold "$threshold" \
      --candidate-top-m 20 \
      --node-weight-mode max_weighted \
      --batch-size 256 \
      --device "$device" \
      --progress-every 25 \
      --out-dir "$test_dir" \
      >"$log_dir/formal_test.log" 2>&1
  fi
fi

if has_phase metrics; then
  mkdir -p "$prediction_dir"
  cp "$test_dir/native_size_predictions.jsonl" \
    "$prediction_dir/${variant}-predictions.jsonl"
  "$python_bin" scripts/evaluate_prediction_embed_soft_f1.py \
    --prediction-dir "$prediction_dir" \
    --out-dir "$root/embed_soft_f1" \
    >"$log_dir/embed_soft_f1.log" 2>&1
  "$python_bin" scripts/evaluate_prediction_citegraph_soft_f1.py \
    --prediction-dir "$prediction_dir" \
    --out-dir "$root/citegraph_soft_f1" \
    --dblp-membership outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv \
    --dblp-resolution 1.5 \
    --uspto-membership outputs/citegraph/uspto_test2019_louvain_r1p5/best_membership.tsv \
    --uspto-resolution 1.5 \
    >"$log_dir/citegraph_soft_f1.log" 2>&1
  "$python_bin" scripts/evaluate_structured_quality_assignments.py \
    --only-taxaresp \
    --out-dir "$root/structured_quality" \
    --taxaresp-dblp "$variant=$test_dir" \
    >"$log_dir/structured_quality.log" 2>&1
fi

echo "representation_ablation_complete=$variant phases=$phases root=$root"
