#!/usr/bin/env bash
set -euo pipefail

# Train the hierarchy-aware boundary student for each of the three additional
# validation-selected DBLP Stage-1 variants. Only seed 13 is used. The full
# train-3000 teacher set is fitted, while a separate 2018 validation teacher
# set selects the best training epoch.

python_bin=${STAGE2_PYTHON:-python}
device=${STAGE2_DEVICE:-auto}
seed=13
epochs=${STAGE2_EPOCHS:-10}
batch_size=${STAGE2_BATCH_SIZE:-128}
hidden_dim=${STAGE2_HIDDEN_DIM:-256}
tree_passes=${STAGE2_TREE_PASSES:-2}
preflight_edges=${STAGE2_PREFLIGHT_EDGES:-512}

validation_sample=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl
validation_history_author_papers=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/author_history_papers.tsv
validation_history_fos_weights=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/history_paper_fos_weights.tsv
expert_profile_dir=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
fos_map_tsv=../data/dblp/FieldsOfStudy.txt
taxonomy_edges=../data/dblp/13.FieldOfStudyChildren.nt
teacher_runner=scripts/bruteforce_teacher_labels_train.py
student_runner=scripts/train_stage2_cut_classifier.py

teacher_root=outputs/oracle_cut_validation_selected_stage1/dblp
student_root=outputs/stage2_training/hierarchy_aware_boundary_validation_selected_stage1_seed13/dblp
preflight_root=cache/stage2_hierarchy_aware_boundary_validation_selected_stage1_seed13/dblp
log_root=logs/stage2_hierarchy_aware_boundary_validation_selected_stage1_seed13/dblp
mkdir -p "$teacher_root" "$student_root" "$preflight_root" "$log_root"

records=(
  "gpt5mini_multilingual_e5_epoch4|outputs/stage1_validation_selection/dblp_grounded_gpt5mini_multilingual_e5_large_instruct_v7_train3000/selection.json|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/together_intfloat_multilingual_e5_large_instruct|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/together_intfloat_multilingual_e5_large_instruct|outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp|4"
  "gptoss20b_text_embedding3small_epoch7|outputs/stage1_validation_selection/dblp_grounded_gptoss20b_text_embedding3small_v7_train3000/selection.json|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500|outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs|7"
  "gptoss20b_multilingual_e5_epoch5|outputs/stage1_validation_selection/dblp_grounded_gptoss20b_multilingual_e5_large_instruct_v7_train3000/selection.json|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/together_intfloat_multilingual_e5_large_instruct|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500/together_intfloat_multilingual_e5_large_instruct|outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp|5"
)

checkpoint_from_selection() {
  local selection=$1
  local expected_epoch=$2
  "$python_bin" - "$selection" "$expected_epoch" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected_epoch = int(sys.argv[2])
selection = json.loads(path.read_text(encoding="utf-8"))
if selection.get("dataset") != "dblp":
    raise SystemExit(f"unexpected dataset in {path}: {selection.get('dataset')!r}")
if int(selection.get("best_epoch", -1)) != expected_epoch:
    raise SystemExit(
        f"expected epoch {expected_epoch}, found {selection.get('best_epoch')} in {path}"
    )
checkpoint = str(selection.get("best_checkpoint") or "")
if not checkpoint:
    raise SystemExit(f"missing best_checkpoint in {path}")
print(checkpoint)
PY
}

validate_record() {
  local record=$1
  local variant selection train_role_dir train_vec_dir dev_role_dir dev_vec_dir history_dir expected_epoch
  IFS='|' read -r variant selection train_role_dir train_vec_dir dev_role_dir dev_vec_dir history_dir expected_epoch <<<"$record"
  local checkpoint
  checkpoint=$(checkpoint_from_selection "$selection" "$expected_epoch")
  local train_labels=$teacher_root/$variant/train_3000/exhaustive_mean_all/edge_labels.tsv
  local required=(
    "$validation_sample"
    "$selection"
    "$checkpoint"
    "$train_role_dir/stage1_task_node_role_descriptions.jsonl"
    "$train_vec_dir/role_description_embedding_ids.tsv"
    "$train_vec_dir/role_description_embeddings.npy"
    "$dev_role_dir/stage1_task_node_role_descriptions.jsonl"
    "$dev_vec_dir/role_description_embedding_ids.tsv"
    "$dev_vec_dir/role_description_embeddings.npy"
    "$validation_history_author_papers"
    "$history_dir/history_paper_embedding_ids.tsv"
    "$history_dir/history_paper_embeddings.npy"
    "$validation_history_fos_weights"
    "$expert_profile_dir"
    "$fos_map_tsv"
    "$taxonomy_edges"
    "$train_labels"
    "$teacher_runner"
    "$student_runner"
  )
  local path
  for path in "${required[@]}"; do
    if [[ ! -e "$path" ]]; then
      echo "missing required input for $variant: $path" >&2
      return 2
    fi
  done
}

validation_teacher_complete() {
  local out_dir=$1
  local checkpoint=$2
  [[ -f "$out_dir/run_config.json" ]] || return 1
  "$python_bin" - "$out_dir/run_config.json" "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ok = (
    int(config.get("papers_requested", -1)) == 500
    and config.get("stage1_checkpoint") == sys.argv[2]
    and config.get("score_space") == "stage1_projected_cosine"
    and config.get("node_weight_mode") == "max_weighted"
    and config.get("region_score_mode") == "mean_all"
)
raise SystemExit(0 if ok else 1)
PY
}

generate_validation_teacher() {
  local record=$1
  local variant selection train_role_dir train_vec_dir dev_role_dir dev_vec_dir history_dir expected_epoch
  IFS='|' read -r variant selection train_role_dir train_vec_dir dev_role_dir dev_vec_dir history_dir expected_epoch <<<"$record"
  local checkpoint out_dir log_file
  checkpoint=$(checkpoint_from_selection "$selection" "$expected_epoch")
  out_dir=$teacher_root/$variant/validation_2018_500/exhaustive_mean_all
  log_file=$log_root/${variant}_validation_teacher.log
  if validation_teacher_complete "$out_dir" "$checkpoint"; then
    echo "[$(date -Is)] skip complete validation teacher: $variant" | tee -a "$log_file"
    return 0
  fi
  if [[ -d "$out_dir" ]] && find "$out_dir" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite incomplete validation teacher output: $out_dir" >&2
    return 2
  fi
  mkdir -p "$out_dir"
  echo "[$(date -Is)] start validation teacher: $variant" | tee "$log_file"
  "$python_bin" "$teacher_runner" \
    --sample-jsonl "$validation_sample" \
    --role-descriptions-jsonl "$dev_role_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$dev_vec_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$dev_vec_dir/role_description_embeddings.npy" \
    --history-author-papers-tsv "$validation_history_author_papers" \
    --history-ids-tsv "$history_dir/history_paper_embedding_ids.tsv" \
    --history-embeddings "$history_dir/history_paper_embeddings.npy" \
    --history-paper-fos-weights-tsv "$validation_history_fos_weights" \
    --expert-profile-dir "$expert_profile_dir" \
    --fos-map-tsv "$fos_map_tsv" \
    --taxonomy-edges "$taxonomy_edges" \
    --stage1-checkpoint "$checkpoint" \
    --device cpu \
    --node-weight-mode max_weighted \
    --region-score-mode mean_all \
    --max-papers 500 \
    --out-dir "$out_dir" >>"$log_file" 2>&1
  validation_teacher_complete "$out_dir" "$checkpoint"
  echo "[$(date -Is)] complete validation teacher: $variant" | tee -a "$log_file"
}

student_complete() {
  local out_dir=$1
  local max_edges=$2
  [[ -f "$out_dir/metrics_summary.json" ]] || return 1
  "$python_bin" - "$out_dir/metrics_summary.json" "$max_edges" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
config = summary.get("config") or {}
expected_max_edges = int(sys.argv[2])
ok = (
    config.get("model_type") == "hybrid_tree_clean"
    and int(config.get("seed", -1)) == 13
    and int(config.get("max_edges", -1)) == expected_max_edges
    and int(config.get("tree_passes", -1)) >= 1
    and bool(summary.get("explicit_dev_split"))
    and Path(sys.argv[1]).with_name("best_model.pt").is_file()
)
raise SystemExit(0 if ok else 1)
PY
}

train_student() {
  local record=$1
  local run_kind=$2
  local variant selection train_role_dir train_vec_dir dev_role_dir dev_vec_dir history_dir expected_epoch
  IFS='|' read -r variant selection train_role_dir train_vec_dir dev_role_dir dev_vec_dir history_dir expected_epoch <<<"$record"
  local train_labels=$teacher_root/$variant/train_3000/exhaustive_mean_all/edge_labels.tsv
  local dev_labels=$teacher_root/$variant/validation_2018_500/exhaustive_mean_all/edge_labels.tsv
  local out_dir log_file max_edges run_epochs run_batch
  if [[ "$run_kind" == preflight ]]; then
    out_dir=$preflight_root/$variant
    log_file=$log_root/${variant}_preflight.log
    max_edges=$preflight_edges
    run_epochs=1
    run_batch=32
  else
    out_dir=$student_root/$variant/hybrid_tree_clean
    log_file=$log_root/${variant}_train.log
    max_edges=0
    run_epochs=$epochs
    run_batch=$batch_size
  fi

  if student_complete "$out_dir" "$max_edges"; then
    echo "[$(date -Is)] skip complete $run_kind student: $variant" | tee -a "$log_file"
    return 0
  fi
  if [[ -d "$out_dir" ]] && find "$out_dir" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite incomplete $run_kind student output: $out_dir" >&2
    return 2
  fi
  mkdir -p "$out_dir"
  echo "[$(date -Is)] start $run_kind student: $variant" | tee "$log_file"
  "$python_bin" "$student_runner" \
    --role-descriptions-jsonl "$train_role_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$train_vec_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$train_vec_dir/role_description_embeddings.npy" \
    --edge-labels-tsv "$train_labels" \
    --dev-role-descriptions-jsonl "$dev_role_dir/stage1_task_node_role_descriptions.jsonl" \
    --dev-role-ids-tsv "$dev_vec_dir/role_description_embedding_ids.tsv" \
    --dev-role-embeddings "$dev_vec_dir/role_description_embeddings.npy" \
    --dev-edge-labels-tsv "$dev_labels" \
    --model-type hybrid_tree_clean \
    --hidden-dim "$hidden_dim" \
    --tree-passes "$tree_passes" \
    --dropout 0.1 \
    --lr 0.001 \
    --weight-decay 0.0001 \
    --batch-size "$run_batch" \
    --epochs "$run_epochs" \
    --seed "$seed" \
    --device "$device" \
    --max-edges "$max_edges" \
    --threshold 0.5 \
    --count-loss-weight 0 \
    --out-dir "$out_dir" >>"$log_file" 2>&1
  student_complete "$out_dir" "$max_edges"
  echo "[$(date -Is)] complete $run_kind student: $variant" | tee -a "$log_file"
}

wait_all() {
  local status=0
  local pid
  for pid in "$@"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  return "$status"
}

for record in "${records[@]}"; do
  validate_record "$record"
done

pids=()
for record in "${records[@]}"; do
  generate_validation_teacher "$record" &
  pids+=("$!")
done
wait_all "${pids[@]}"

pids=()
for record in "${records[@]}"; do
  train_student "$record" preflight &
  pids+=("$!")
done
wait_all "${pids[@]}"

pids=()
for record in "${records[@]}"; do
  train_student "$record" formal &
  pids+=("$!")
done
wait_all "${pids[@]}"

"$python_bin" - "$student_root" "${records[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs = []
for record in sys.argv[2:]:
    variant = record.split("|", 1)[0]
    out_dir = root / variant / "hybrid_tree_clean"
    summary = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    runs.append(
        {
            "variant": variant,
            "output_dir": str(out_dir),
            "best_epoch": summary["best_epoch"],
            "input_dim": summary["input_dim"],
            "train_papers": summary["train_papers"],
            "train_edges": summary["train_edges"],
            "dev_papers": summary["dev_papers"],
            "dev_edges": summary["dev_edges"],
            "pos_weight": summary["pos_weight"],
            "dev_metrics": summary["dev_metrics"],
        }
    )
manifest = {
    "dataset": "dblp",
    "model": "hierarchy_aware_boundary_student",
    "implementation_model_type": "hybrid_tree_clean",
    "seed": 13,
    "runs": runs,
}
payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
(root / "manifest.json").write_text(payload, encoding="utf-8")
print(payload, end="")
PY
