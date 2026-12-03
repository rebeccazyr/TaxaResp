#!/usr/bin/env bash
set -euo pipefail

# Run the three Stage-2 responsibility partitioning/assignment ablations:
#
#   local_teacher      regenerate local labels, train full hierarchy student,
#                      tune xi on validation, decode with Hungarian matching
#   local_edge         reuse structured labels, train local-only student,
#                      tune xi on validation, decode with Hungarian matching
#   independent_owner  reuse each full model and its selected xi, replace only
#                      Hungarian matching with per-region argmax and merge
#                      repeated-owner responsibilities before evaluation
#
# Required: set STAGE2_SEEDS to the selected run IDs (currently seed 13 only),
# then invoke this script.
#
# Override FULL_MODEL_TEMPLATE and FULL_THRESHOLD_TEMPLATE when the selected
# checkpoints use a different directory convention. Both accept the literal
# token {seed}.

python_bin=${STAGE2_PYTHON:-python}
device=${STAGE2_DEVICE:-auto}
teacher_device=${STAGE2_TEACHER_DEVICE:-cpu}
seed_text=${STAGE2_SEEDS:-}
if [[ -z "$seed_text" ]]; then
  echo "STAGE2_SEEDS is required (comma-separated IDs of the full runs)" >&2
  exit 2
fi
IFS=',' read -r -a seeds <<<"$seed_text"

epochs=${STAGE2_EPOCHS:-10}
batch_size=${STAGE2_BATCH_SIZE:-128}
hidden_dim=${STAGE2_HIDDEN_DIM:-256}
tree_passes=${STAGE2_TREE_PASSES:-2}
candidate_top_m=${CANDIDATE_TOP_M:-20}
threshold_grid=${STAGE2_THRESHOLD_GRID:-}
phases=${STAGE2_PHASES:-labels,train,tune,decode,metrics}
output_root=${STAGE2_ABLATION_ROOT:-outputs/stage2_ablations/responsibility_partitioning_assignment}
log_root=${STAGE2_ABLATION_LOG_ROOT:-logs/stage2_ablations/responsibility_partitioning_assignment}
mkdir -p "$output_root" "$log_root"

stage1_checkpoint=${STAGE1_CHECKPOINT:-cache/stage1_grounded_ancestor_owned_validation_selected_checkpoints/dblp/checkpoint_epoch_0005.pt}
structured_labels=${STRUCTURED_LABELS:-outputs/oracle_cut_selected_stage1_grounded_gpt5mini_openai1536/dblp/train_3000/exhaustive_mean_all/edge_labels.tsv}
local_labels_root=${LOCAL_TEACHER_LABEL_ROOT:-outputs/oracle_cut_selected_stage1_grounded_gpt5mini_openai1536/dblp/train_3000/local_teacher}
full_model_template=${FULL_MODEL_TEMPLATE:-}
if [[ -z "$full_model_template" ]]; then
  full_model_template='outputs/stage2_training/dblp_grounded_gpt5mini_openai1536_hierarchy_student_seed{seed}'
fi
full_threshold_template=${FULL_THRESHOLD_TEMPLATE:-}
if [[ -z "$full_threshold_template" ]]; then
  full_threshold_template='outputs/stage2_training/dblp_grounded_gpt5mini_openai1536_hierarchy_student_seed{seed}_validation_2018_threshold_macro_variable_f1_topm20/best_threshold.json'
fi

train_sample=outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl
train_role_dir=outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000
train_history_dir=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs

validation_sample=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl
validation_role_dir=outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500
validation_history_dir=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs

test_sample=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl
test_role_dir=outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5
test_history_input_dir=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs
test_history_embedding_dir=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embeddings_openai

expert_profile_train=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
expert_profile_test=outputs/expert_profile_cutoffs/pre_2019_for_test_2019_2020
fos_map_tsv=../data/dblp/FieldsOfStudy.txt
taxonomy_edges=../data/dblp/13.FieldOfStudyChildren.nt

has_phase() {
  local phase=$1
  [[ ",$phases," == *",$phase,"* ]]
}

expand_seed_template() {
  local template=$1
  local seed=$2
  echo "$template" | sed "s/{seed}/$seed/g"
}

require_path() {
  local path=$1
  if [[ ! -e "$path" ]]; then
    echo "missing_required_path: $path" >&2
    exit 2
  fi
}

selected_threshold() {
  local path=$1
  "$python_bin" - "$path" <<'PY'
import json
import sys
from pathlib import Path

value = float(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["best_threshold"])
if not 0.0 <= value <= 1.0:
    raise SystemExit(f"selected threshold outside [0,1]: {value}")
print(value)
PY
}

training_complete() {
  local directory=$1
  [[ -f "$directory/best_model.pt" && -f "$directory/run_config.json" && -f "$directory/metrics_summary.json" ]]
}

threshold_complete() {
  local directory=$1
  [[ -f "$directory/best_threshold.json" && -f "$directory/run_config.json" ]]
}

decode_complete() {
  local directory=$1
  [[ -f "$directory/metrics_summary.tsv" \
    && -f "$directory/per_task_metrics.tsv" \
    && -f "$directory/native_size_predictions.jsonl" \
    && -f "$directory/region_assignments.tsv" \
    && -f "$directory/raw_region_assignments.tsv" \
    && -f "$directory/run_config.json" ]]
}

train_student() {
  local seed=$1
  local variant=$2
  local model_type=$3
  local labels=$4
  local out_dir=$output_root/seed${seed}/$variant/model
  local log_file=$log_root/seed${seed}_${variant}_train.log
  if training_complete "$out_dir"; then
    echo "skip_complete_training seed=$seed variant=$variant"
    return
  fi
  mkdir -p "$out_dir"
  "$python_bin" scripts/train_stage2_cut_classifier.py \
    --role-descriptions-jsonl "$train_role_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$train_role_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$train_role_dir/role_description_embeddings.npy" \
    --edge-labels-tsv "$labels" \
    --model-type "$model_type" \
    --hidden-dim "$hidden_dim" \
    --tree-passes "$tree_passes" \
    --dropout 0.1 \
    --lr 0.001 \
    --weight-decay 0.0001 \
    --batch-size "$batch_size" \
    --epochs "$epochs" \
    --dev-frac 0.15 \
    --seed "$seed" \
    --device "$device" \
    --threshold 0.5 \
    --out-dir "$out_dir" 2>&1 | tee "$log_file"
}

tune_threshold() {
  local seed=$1
  local variant=$2
  local model_dir=$output_root/seed${seed}/$variant/model
  local out_dir=$output_root/seed${seed}/$variant/threshold_selection
  local log_file=$log_root/seed${seed}_${variant}_threshold.log
  if threshold_complete "$out_dir"; then
    echo "skip_complete_threshold seed=$seed variant=$variant"
    return
  fi
  local selected_grid=$threshold_grid
  if [[ -z "$selected_grid" ]]; then
    selected_grid=$(
      "$python_bin" - <<'PY'
print(",".join(f"{value / 100:.2f}" for value in range(5, 96)))
PY
    )
  fi
  mkdir -p "$out_dir"
  "$python_bin" scripts/tune_stage2_v7_cut_threshold.py \
    --sample-jsonl "$validation_sample" \
    --role-descriptions-jsonl "$validation_role_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$validation_role_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$validation_role_dir/role_description_embeddings.npy" \
    --history-author-papers-tsv "$validation_history_dir/author_history_papers.tsv" \
    --history-ids-tsv "$validation_history_dir/history_paper_embedding_ids.tsv" \
    --history-embeddings "$validation_history_dir/history_paper_embeddings.npy" \
    --history-paper-fos-weights-tsv "$validation_history_dir/history_paper_fos_weights.tsv" \
    --expert-profile-dir "$expert_profile_train" \
    --fos-map-tsv "$fos_map_tsv" \
    --taxonomy-edges "$taxonomy_edges" \
    --model-dirs "$model_dir" \
    --stage1-checkpoint "$stage1_checkpoint" \
    --threshold-grid "$selected_grid" \
    --candidate-top-m "$candidate_top_m" \
    --selection-metric macro_f1_dedup \
    --batch-size 256 \
    --device "$device" \
    --out-dir "$out_dir" 2>&1 | tee "$log_file"
}

decode_variant() {
  local seed=$1
  local variant=$2
  local model_dir=$3
  local threshold_file=$4
  local owner_decoder=$5
  local out_dir=$output_root/seed${seed}/$variant/test_2019
  local log_file=$log_root/seed${seed}_${variant}_test.log
  if decode_complete "$out_dir"; then
    echo "skip_complete_decode seed=$seed variant=$variant"
    return
  fi
  local threshold
  threshold=$(selected_threshold "$threshold_file")
  mkdir -p "$out_dir"
  "$python_bin" scripts/evaluate_stage2_cut_classifier_official.py \
    --split-label formal_test_2019_500 \
    --sample-jsonl "$test_sample" \
    --role-descriptions-jsonl "$test_role_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$test_role_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$test_role_dir/role_description_embeddings.npy" \
    --history-author-papers-tsv "$test_history_input_dir/author_history_papers.tsv" \
    --history-ids-tsv "$test_history_embedding_dir/history_paper_embedding_ids.tsv" \
    --history-embeddings "$test_history_embedding_dir/history_paper_embeddings.npy" \
    --history-paper-fos-weights-tsv "$test_history_input_dir/history_paper_fos_weights.tsv" \
    --expert-profile-dir "$expert_profile_test" \
    --fos-map-tsv "$fos_map_tsv" \
    --taxonomy-edges "$taxonomy_edges" \
    --model-dir "$model_dir" \
    --stage1-checkpoint "$stage1_checkpoint" \
    --threshold "$threshold" \
    --owner-decoder "$owner_decoder" \
    --candidate-top-m "$candidate_top_m" \
    --node-weight-mode max_weighted \
    --batch-size 256 \
    --device "$device" \
    --out-dir "$out_dir" 2>&1 | tee "$log_file"
}

common_required=(
  "$stage1_checkpoint"
  "$structured_labels"
  "$train_sample"
  "$train_role_dir/stage1_task_node_role_descriptions.jsonl"
  "$train_role_dir/role_description_embedding_ids.tsv"
  "$train_role_dir/role_description_embeddings.npy"
  "$train_history_dir/author_history_papers.tsv"
  "$train_history_dir/history_paper_embedding_ids.tsv"
  "$train_history_dir/history_paper_embeddings.npy"
  "$train_history_dir/history_paper_fos_weights.tsv"
  "$validation_sample"
  "$validation_role_dir/stage1_task_node_role_descriptions.jsonl"
  "$validation_role_dir/role_description_embedding_ids.tsv"
  "$validation_role_dir/role_description_embeddings.npy"
  "$validation_history_dir/author_history_papers.tsv"
  "$validation_history_dir/history_paper_embedding_ids.tsv"
  "$validation_history_dir/history_paper_embeddings.npy"
  "$validation_history_dir/history_paper_fos_weights.tsv"
  "$test_sample"
  "$test_role_dir/stage1_task_node_role_descriptions.jsonl"
  "$test_role_dir/role_description_embedding_ids.tsv"
  "$test_role_dir/role_description_embeddings.npy"
  "$test_history_input_dir/author_history_papers.tsv"
  "$test_history_input_dir/history_paper_fos_weights.tsv"
  "$test_history_embedding_dir/history_paper_embedding_ids.tsv"
  "$test_history_embedding_dir/history_paper_embeddings.npy"
  "$expert_profile_train"
  "$expert_profile_test"
  "$fos_map_tsv"
  "$taxonomy_edges"
)
for path in "${common_required[@]}"; do
  require_path "$path"
done

if has_phase labels; then
  if [[ -f "$local_labels_root/edge_labels.tsv" && -f "$local_labels_root/run_config.json" ]]; then
    echo "skip_complete_local_teacher_labels"
  else
    mkdir -p "$local_labels_root"
    "$python_bin" scripts/generate_local_teacher_labels.py \
      --sample-jsonl "$train_sample" \
      --role-descriptions-jsonl "$train_role_dir/stage1_task_node_role_descriptions.jsonl" \
      --role-ids-tsv "$train_role_dir/role_description_embedding_ids.tsv" \
      --role-embeddings "$train_role_dir/role_description_embeddings.npy" \
      --history-author-papers-tsv "$train_history_dir/author_history_papers.tsv" \
      --history-ids-tsv "$train_history_dir/history_paper_embedding_ids.tsv" \
      --history-embeddings "$train_history_dir/history_paper_embeddings.npy" \
      --history-paper-fos-weights-tsv "$train_history_dir/history_paper_fos_weights.tsv" \
      --expert-profile-dir "$expert_profile_train" \
      --fos-map-tsv "$fos_map_tsv" \
      --taxonomy-edges "$taxonomy_edges" \
      --stage1-checkpoint "$stage1_checkpoint" \
      --device "$teacher_device" \
      --node-weight-mode max_weighted \
      --max-papers 3000 \
      --out-dir "$local_labels_root" 2>&1 | tee "$log_root/local_teacher_labels.log"
  fi
fi

if has_phase train; then
  require_path "$local_labels_root/edge_labels.tsv"
  for seed in "${seeds[@]}"; do
    train_student "$seed" local_teacher hybrid_tree_clean "$local_labels_root/edge_labels.tsv"
    train_student "$seed" local_edge edge_mlp_clean "$structured_labels"
  done
fi

if has_phase tune; then
  for seed in "${seeds[@]}"; do
    tune_threshold "$seed" local_teacher
    tune_threshold "$seed" local_edge
  done
fi

if has_phase decode; then
  for seed in "${seeds[@]}"; do
    local_teacher_model=$output_root/seed${seed}/local_teacher/model
    local_edge_model=$output_root/seed${seed}/local_edge/model
    local_teacher_threshold=$output_root/seed${seed}/local_teacher/threshold_selection/best_threshold.json
    local_edge_threshold=$output_root/seed${seed}/local_edge/threshold_selection/best_threshold.json
    full_model=$(expand_seed_template "$full_model_template" "$seed")
    full_threshold=$(expand_seed_template "$full_threshold_template" "$seed")

    require_path "$local_teacher_model/best_model.pt"
    require_path "$local_teacher_threshold"
    require_path "$local_edge_model/best_model.pt"
    require_path "$local_edge_threshold"
    require_path "$full_model/best_model.pt"
    require_path "$full_model/run_config.json"
    require_path "$full_threshold"

    decode_variant "$seed" local_teacher "$local_teacher_model" "$local_teacher_threshold" hungarian
    decode_variant "$seed" local_edge "$local_edge_model" "$local_edge_threshold" hungarian
    decode_variant "$seed" independent_owner "$full_model" "$full_threshold" independent
  done
fi

if has_phase metrics; then
  prediction_dir=$output_root/metrics/prediction_files
  embed_dir=$output_root/metrics/embed_soft_f1
  cite_dir=$output_root/metrics/citegraph_soft_f1
  structure_dir=$output_root/metrics/structured_quality
  mkdir -p "$prediction_dir" "$embed_dir" "$cite_dir" "$structure_dir"
  structure_args=()
  for seed in "${seeds[@]}"; do
    for variant in local_teacher local_edge independent_owner; do
      test_dir=$output_root/seed${seed}/$variant/test_2019
      require_path "$test_dir/native_size_predictions.jsonl"
      require_path "$test_dir/region_assignments.tsv"
      cp -f \
        "$test_dir/native_size_predictions.jsonl" \
        "$prediction_dir/seed${seed}_${variant}.jsonl"
      structure_args+=(
        --taxaresp-dblp
        "seed${seed}_${variant}=$test_dir"
      )
    done
  done

  "$python_bin" scripts/evaluate_prediction_embed_soft_f1.py \
    --prediction-dir "$prediction_dir" \
    --out-dir "$embed_dir" \
    --dblp-threshold 0.3065 \
    --uspto-threshold 0.2989

  "$python_bin" scripts/evaluate_prediction_citegraph_soft_f1.py \
    --prediction-dir "$prediction_dir" \
    --out-dir "$cite_dir" \
    --dblp-membership outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv \
    --dblp-resolution 1.5 \
    --uspto-membership outputs/citegraph/uspto_test2019_louvain_r1p5/best_membership.tsv \
    --uspto-resolution 1.5

  "$python_bin" scripts/evaluate_structured_quality_assignments.py \
    --only-taxaresp \
    "${structure_args[@]}" \
    --out-dir "$structure_dir"

  "$python_bin" - "$output_root" "$seed_text" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
seeds = [int(value) for value in sys.argv[2].split(",") if value]

def read_tsv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))

embed = {
    Path(row["prediction_file"]).stem: row
    for row in read_tsv(root / "metrics/embed_soft_f1/primary_metrics.tsv")
    if row["dataset"] == "DBLP" and row["variant"] == "natural_team"
}
cite = {
    Path(row["prediction_file"]).stem: row
    for row in read_tsv(root / "metrics/citegraph_soft_f1/primary_metrics.tsv")
    if row["dataset"] == "DBLP" and row["variant"] == "natural_team"
}
structure = {
    row["method"]: row
    for row in read_tsv(root / "metrics/structured_quality/structured_quality_summary.tsv")
    if row["dataset"] == "dblp"
}
rows = []
for seed in seeds:
    for variant in ("local_teacher", "local_edge", "independent_owner"):
        label = f"seed{seed}_{variant}"
        native_rows = read_tsv(root / f"seed{seed}/{variant}/test_2019/metrics_summary.tsv")
        if len(native_rows) != 1:
            raise ValueError(f"expected one native summary for {label}")
        native = native_rows[0]
        rows.append(
            {
                "seed": seed,
                "variant": variant,
                "stage_role": 1,
                "stage_align": 1,
                "stage_struct": 0,
                "macro_exact_f1_percent": 100.0 * float(native["macro_f1_dedup"]),
                "macro_embed_soft_f1_percent": float(
                    embed[label]["macro_embed_soft_f1_percent"]
                ),
                "macro_citegraph_soft_f1_percent": float(
                    cite[label]["macro_citegraph_soft_f1_percent"]
                ),
                "size_mae": float(native["size_mae"]),
                "mean_predicted_team_size": float(native["avg_pred_size_dedup"]),
                "duplicate_region_owner_assignments": int(
                    native["duplicate_region_owner_assignments"]
                ),
                "papers_with_duplicate_region_owners": int(
                    native["papers_with_duplicate_region_owners"]
                ),
                "owner_fit": float(structure[label]["owner_fit"]),
                "responsibility_compactness": float(
                    structure[label]["responsibility_compactness"]
                ),
                "load_cv": float(structure[label]["load_cv"]),
            }
        )
summary_path = root / "metrics/ablation_metrics_by_seed.tsv"
with summary_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
(root / "metrics/ablation_metrics_by_seed.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
fi

"$python_bin" - "$output_root" "$seed_text" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
seeds = [int(value) for value in sys.argv[2].split(",") if value]
manifest = {
    "stage": "Responsibility partitioning and assignment",
    "stage_markers": {"Role": True, "Align": True, "Struct": False},
    "seeds": seeds,
    "variants": {
        "local_teacher": {
            "regenerate_teacher_labels": True,
            "retrain_boundary_student": "hybrid_tree_clean",
            "test_owner_decoder": "hungarian",
        },
        "local_edge": {
            "regenerate_teacher_labels": False,
            "retrain_boundary_student": "edge_mlp_clean",
            "test_owner_decoder": "hungarian",
        },
        "independent_owner": {
            "regenerate_teacher_labels": False,
            "retrain_boundary_student": False,
            "test_owner_decoder": "independent_argmax_then_merge_by_owner",
        },
    },
}
(root / "ablation_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(manifest, ensure_ascii=False, indent=2))
PY

echo "ablation_output_root=$output_root"
