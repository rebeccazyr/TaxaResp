#!/usr/bin/env bash
set -euo pipefail

# End-to-end DBLP Table-4 run:
# Pairwise-uniform Stage 1 -> dev checkpoint selection -> exact Stage-2 teacher
# -> hierarchy-aware Stage-2 student -> dev threshold selection -> frozen 2019
# test inference -> embedding- and CiteGraph-soft metrics.

python_bin="${PYTHON_BIN:-python}"
device="${DEVICE:-auto}"
stage1_epochs="${STAGE1_EPOCHS:-10}"
stage2_epochs="${STAGE2_EPOCHS:-10}"
candidate_top_m="${CANDIDATE_TOP_M:-20}"

stage1_out=outputs/stage1_training/dblp_grounded_ancestor_owned_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13_pairwise_uniform
selection_out=outputs/stage1_validation_selection/dblp_grounded_gpt5mini_text3small_v7_train3000_pairwise_uniform
teacher_out=outputs/oracle_cut_stage1_objectives/dblp/pairwise_uniform_selected/train_3000/exhaustive_mean_all
stage2_root=outputs/stage2_training/hierarchy_aware_boundary_pairwise_uniform_seed13/dblp
stage2_model=$stage2_root/hybrid_tree_clean
threshold_out=$stage2_root/threshold_selection_macro_variable_f1_topm${candidate_top_m}
formal_out=$stage2_root/formal_test_fixed_threshold_topm${candidate_top_m}
prediction_dir=$formal_out/prediction_files
log_root=logs/dblp_pairwise_uniform_end_to_end
mkdir -p "$log_root"

require_empty_or_complete() {
  local directory=$1
  local marker=$2
  if [[ -f "$marker" ]]; then
    return 0
  fi
  if [[ -d "$directory" ]] && find "$directory" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite incomplete output: $directory" >&2
    return 2
  fi
}

if [[ ! -f "$stage1_out/summary.json" ]]; then
  require_empty_or_complete "$stage1_out" "$stage1_out/summary.json"
  STAGE1_PYTHON="$python_bin" \
  STAGE1_DEVICE="$device" \
  STAGE1_EPOCHS="$stage1_epochs" \
  STAGE1_OUT_DIR="$stage1_out" \
    scripts/run_stage1_v7_pairwise_uniform_train3000.sh dblp \
    2>&1 | tee "$log_root/01_stage1_train.log"
fi

if [[ ! -f "$selection_out/selection.json" ]]; then
  require_empty_or_complete "$selection_out" "$selection_out/selection.json"
  "$python_bin" scripts/select_stage1_projector_on_validation.py \
    --dataset dblp \
    --checkpoint-dir "$stage1_out/checkpoints" \
    --sample-jsonl outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl \
    --candidate-pool-sample-jsonl outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl \
    --role-descriptions-jsonl outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/stage1_task_node_role_descriptions.jsonl \
    --role-ids-tsv outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/role_description_embedding_ids.tsv \
    --role-embeddings outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/role_description_embeddings.npy \
    --history-author-papers-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/author_history_papers.tsv \
    --history-ids-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_embedding_ids.tsv \
    --history-embeddings outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_embeddings.npy \
    --history-paper-node-weights-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_fos_weights.tsv \
    --fos-map-tsv ../data/dblp/FieldsOfStudy.txt \
    --taxonomy-edges ../data/dblp/13.FieldOfStudyChildren.nt \
    --device cpu \
    --out-dir "$selection_out" \
    2>&1 | tee "$log_root/02_stage1_dev_selection.log"
fi

stage1_checkpoint=$(
  "$python_bin" - "$selection_out/selection.json" <<'PY'
import json
import sys
from pathlib import Path

selection = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(selection["best_checkpoint"])
PY
)
stage1_epoch=$(
  "$python_bin" - "$selection_out/selection.json" <<'PY'
import json
import sys
from pathlib import Path

selection = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(selection["best_epoch"])
PY
)

if [[ ! -f "$teacher_out/edge_labels.tsv" ]]; then
  require_empty_or_complete "$teacher_out" "$teacher_out/edge_labels.tsv"
  STAGE1_SELECTION_JSON="$selection_out/selection.json" \
  TEACHER_OUT_DIR="$teacher_out" \
  TEACHER_PYTHON="$python_bin" \
  TEACHER_DEVICE=cpu \
  TEACHER_METHOD=exhaustive \
  REGION_SCORE_MODE=mean_all \
    scripts/run_selected_stage1_teacher_labels.sh dblp 3000 \
    2>&1 | tee "$log_root/03_stage2_teacher_labels.log"
fi

if [[ ! -f "$stage2_model/best_model.pt" ]]; then
  require_empty_or_complete "$stage2_model" "$stage2_model/best_model.pt"
  "$python_bin" scripts/train_stage2_cut_classifier.py \
    --role-descriptions-jsonl outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/stage1_task_node_role_descriptions.jsonl \
    --role-ids-tsv outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/role_description_embedding_ids.tsv \
    --role-embeddings outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/role_description_embeddings.npy \
    --edge-labels-tsv "$teacher_out/edge_labels.tsv" \
    --model-type hybrid_tree_clean \
    --hidden-dim 256 \
    --tree-passes 2 \
    --dropout 0.1 \
    --lr 0.001 \
    --weight-decay 0.0001 \
    --batch-size 128 \
    --epochs "$stage2_epochs" \
    --dev-frac 0.15 \
    --seed 13 \
    --device "$device" \
    --threshold 0.5 \
    --count-loss-weight 0 \
    --out-dir "$stage2_model" \
    2>&1 | tee "$log_root/04_stage2_student_train.log"
fi

if [[ ! -f "$threshold_out/best_threshold.json" ]]; then
  require_empty_or_complete "$threshold_out" "$threshold_out/best_threshold.json"
  "$python_bin" scripts/tune_stage2_v7_cut_threshold.py \
    --sample-jsonl outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl \
    --role-descriptions-jsonl outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/stage1_task_node_role_descriptions.jsonl \
    --role-ids-tsv outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/role_description_embedding_ids.tsv \
    --role-embeddings outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/role_description_embeddings.npy \
    --history-author-papers-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/author_history_papers.tsv \
    --history-ids-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/history_paper_embedding_ids.tsv \
    --history-embeddings outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/history_paper_embeddings.npy \
    --history-paper-fos-weights-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/history_paper_fos_weights.tsv \
    --expert-profile-dir outputs/expert_profile_cutoffs/pre_2018_for_valid_2018 \
    --fos-map-tsv ../data/dblp/FieldsOfStudy.txt \
    --taxonomy-edges ../data/dblp/13.FieldOfStudyChildren.nt \
    --model-dirs "$stage2_model" \
    --stage1-checkpoint "$stage1_checkpoint" \
    --threshold-grid "$("$python_bin" - <<'PY'
print(",".join(f"{value / 100:.2f}" for value in range(5, 96)))
PY
)" \
    --candidate-top-m "$candidate_top_m" \
    --selection-metric macro_f1_dedup \
    --batch-size 256 \
    --device "$device" \
    --progress-every 25 \
    --out-dir "$threshold_out" \
    2>&1 | tee "$log_root/05_stage2_dev_threshold.log"
fi

fixed_threshold=$(
  "$python_bin" - "$threshold_out/best_threshold.json" <<'PY'
import json
import sys
from pathlib import Path

selected = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(selected["best_threshold"])
PY
)

if [[ ! -f "$formal_out/native_size_predictions.jsonl" ]]; then
  require_empty_or_complete "$formal_out" "$formal_out/native_size_predictions.jsonl"
  "$python_bin" scripts/evaluate_stage2_cut_classifier_official.py \
    --split-label dblp_test_2019_hist_ge5 \
    --sample-jsonl outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl \
    --role-descriptions-jsonl outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5/stage1_task_node_role_descriptions.jsonl \
    --role-ids-tsv outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5/role_description_embedding_ids.tsv \
    --role-embeddings outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5/role_description_embeddings.npy \
    --history-author-papers-tsv outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs/author_history_papers.tsv \
    --history-ids-tsv outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embeddings_openai/history_paper_embedding_ids.tsv \
    --history-embeddings outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embeddings_openai/history_paper_embeddings.npy \
    --history-paper-fos-weights-tsv outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs/history_paper_fos_weights.tsv \
    --expert-profile-dir outputs/expert_profile_cutoffs/pre_2019_for_test_2019_2020 \
    --fos-map-tsv ../data/dblp/FieldsOfStudy.txt \
    --taxonomy-edges ../data/dblp/13.FieldOfStudyChildren.nt \
    --model-dir "$stage2_model" \
    --stage1-checkpoint "$stage1_checkpoint" \
    --threshold "$fixed_threshold" \
    --candidate-top-m "$candidate_top_m" \
    --node-weight-mode max_weighted \
    --batch-size 256 \
    --device "$device" \
    --progress-every 25 \
    --out-dir "$formal_out" \
    2>&1 | tee "$log_root/06_formal_test.log"
fi

mkdir -p "$prediction_dir"
cp "$formal_out/native_size_predictions.jsonl" "$prediction_dir/pairwise_uniform.jsonl"

if [[ ! -f "$formal_out/embed_soft_f1/primary_metrics.tsv" ]]; then
  require_empty_or_complete "$formal_out/embed_soft_f1" "$formal_out/embed_soft_f1/primary_metrics.tsv"
  "$python_bin" scripts/evaluate_prediction_embed_soft_f1.py \
    --prediction-dir "$prediction_dir" \
    --out-dir "$formal_out/embed_soft_f1" \
    2>&1 | tee "$log_root/07_embed_soft_f1.log"
fi

if [[ ! -f "$formal_out/citegraph_soft_f1/primary_metrics.tsv" ]]; then
  require_empty_or_complete "$formal_out/citegraph_soft_f1" "$formal_out/citegraph_soft_f1/primary_metrics.tsv"
  "$python_bin" scripts/evaluate_prediction_citegraph_soft_f1.py \
    --prediction-dir "$prediction_dir" \
    --dblp-membership outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv \
    --dblp-resolution 1.5 \
    --uspto-membership outputs/citegraph/uspto_test2019_louvain_r1p5/best_membership.tsv \
    --uspto-resolution 1.5 \
    --out-dir "$formal_out/citegraph_soft_f1" \
    2>&1 | tee "$log_root/08_citegraph_soft_f1.log"
fi

stage2_epoch=$(
  "$python_bin" - "$stage2_model/metrics_summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(summary["best_epoch"])
PY
)

"$python_bin" scripts/summarize_single_stage2_formal_metrics.py \
  --root "$formal_out" \
  --dataset DBLP \
  --formal-test-split test_2019_500_hist_ge5 \
  --stage1-epoch "$stage1_epoch" \
  --stage2-epoch "$stage2_epoch" \
  --fixed-threshold "$fixed_threshold" \
  2>&1 | tee "$log_root/09_summary.log"

echo "pairwise_uniform_end_to_end_complete=1"
echo "summary=$formal_out/summary.tsv"
