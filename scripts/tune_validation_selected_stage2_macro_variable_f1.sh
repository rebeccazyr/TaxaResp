#!/usr/bin/env bash
set -euo pipefail

# Select one global cut threshold per seed-13 hierarchy-aware boundary student
# on all 500 DBLP 2018 validation tasks. The objective is macro variable-size
# team F1 after independent edge thresholding, connected components, projected
# Top-20 candidate retrieval, summed region evidence, and Hungarian assignment.

python_bin=${THRESHOLD_PYTHON:-python}
device=${THRESHOLD_DEVICE:-auto}
candidate_top_m=${CANDIDATE_TOP_M:-20}
tuner=scripts/tune_stage2_v7_cut_threshold.py
threshold_grid=$(
  "$python_bin" - <<'PY'
print(",".join(f"{value / 100:.2f}" for value in range(5, 96)))
PY
)

sample_jsonl=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl
history_author_papers=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/author_history_papers.tsv
history_fos_weights=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs/history_paper_fos_weights.tsv
expert_profile_dir=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
fos_map_tsv=../data/dblp/FieldsOfStudy.txt
taxonomy_edges=../data/dblp/13.FieldOfStudyChildren.nt

stage2_root=outputs/stage2_training/hierarchy_aware_boundary_validation_selected_stage1_seed13/dblp
output_root=$stage2_root/threshold_selection_macro_variable_f1_topm${candidate_top_m}
preflight_root=cache/stage2_threshold_selection_macro_variable_f1_topm${candidate_top_m}/dblp
log_root=logs/stage2_threshold_selection_macro_variable_f1_topm${candidate_top_m}/dblp
mkdir -p "$output_root" "$preflight_root" "$log_root"

records=(
  "gpt5mini_multilingual_e5_epoch4|$stage2_root/gpt5mini_multilingual_e5_epoch4/hybrid_tree_clean|outputs/stage1_validation_selection/dblp_grounded_gpt5mini_multilingual_e5_large_instruct_v7_train3000/selection.json|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/validation_2018_500/together_intfloat_multilingual_e5_large_instruct|outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp|4"
  "gptoss20b_text_embedding3small_epoch7|$stage2_root/gptoss20b_text_embedding3small_epoch7/hybrid_tree_clean|outputs/stage1_validation_selection/dblp_grounded_gptoss20b_text_embedding3small_v7_train3000/selection.json|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500|outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs|7"
  "gptoss20b_multilingual_e5_epoch5|$stage2_root/gptoss20b_multilingual_e5_epoch5/hybrid_tree_clean|outputs/stage1_validation_selection/dblp_grounded_gptoss20b_multilingual_e5_large_instruct_v7_train3000/selection.json|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/validation_2018_500/together_intfloat_multilingual_e5_large_instruct|outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp|5"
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
        f"expected Stage-1 epoch {expected_epoch}, found {selection.get('best_epoch')} in {path}"
    )
checkpoint = str(selection.get("best_checkpoint") or "")
if not checkpoint:
    raise SystemExit(f"missing best_checkpoint in {path}")
print(checkpoint)
PY
}

validate_record() {
  local record=$1
  local variant model_dir selection role_dir role_vec_dir history_dir expected_epoch
  IFS='|' read -r variant model_dir selection role_dir role_vec_dir history_dir expected_epoch <<<"$record"
  local checkpoint
  checkpoint=$(checkpoint_from_selection "$selection" "$expected_epoch")
  local required=(
    "$sample_jsonl"
    "$history_author_papers"
    "$history_fos_weights"
    "$expert_profile_dir"
    "$fos_map_tsv"
    "$taxonomy_edges"
    "$tuner"
    "$model_dir/run_config.json"
    "$model_dir/best_model.pt"
    "$selection"
    "$checkpoint"
    "$role_dir/stage1_task_node_role_descriptions.jsonl"
    "$role_vec_dir/role_description_embedding_ids.tsv"
    "$role_vec_dir/role_description_embeddings.npy"
    "$history_dir/history_paper_embedding_ids.tsv"
    "$history_dir/history_paper_embeddings.npy"
  )
  local path
  for path in "${required[@]}"; do
    if [[ ! -e "$path" ]]; then
      echo "missing threshold-tuning input for $variant: $path" >&2
      return 2
    fi
  done
}

run_complete() {
  local out_dir=$1
  local expected_papers=$2
  local expected_grid_size=$3
  [[ -f "$out_dir/best_threshold.json" && -f "$out_dir/run_config.json" && -f "$out_dir/best_threshold_per_task.tsv" ]] || return 1
  "$python_bin" - "$out_dir/best_threshold.json" "$out_dir/run_config.json" "$out_dir/best_threshold_per_task.tsv" "$expected_papers" "$expected_grid_size" <<'PY'
import csv
import json
import sys
from pathlib import Path

best = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
with Path(sys.argv[3]).open("r", encoding="utf-8", newline="") as handle:
    per_task_rows = list(csv.DictReader(handle, delimiter="\t"))
expected_papers = int(sys.argv[4])
expected_grid_size = int(sys.argv[5])
metrics = best.get("best_mean_metrics") or {}
ok = (
    best.get("selection_metric") == "macro_f1_dedup"
    and int(metrics.get("models", -1)) == 1
    and len(per_task_rows) == expected_papers
    and 0.0 <= float(best.get("best_threshold", -1.0)) <= 1.0
    and config.get("selection_metric") == "macro_f1_dedup"
    and int(config.get("candidate_top_m", -1)) == 20
    and len(config.get("threshold_grid") or []) == expected_grid_size
    and config.get("test_split_used_for_selection") is False
)
raise SystemExit(0 if ok else 1)
PY
}

run_tuning() {
  local record=$1
  local kind=$2
  local variant model_dir selection role_dir role_vec_dir history_dir expected_epoch
  IFS='|' read -r variant model_dir selection role_dir role_vec_dir history_dir expected_epoch <<<"$record"
  local checkpoint out_dir log_file grid max_papers grid_size
  checkpoint=$(checkpoint_from_selection "$selection" "$expected_epoch")
  if [[ "$kind" == preflight ]]; then
    out_dir=$preflight_root/$variant
    log_file=$log_root/${variant}_preflight.log
    grid=0.30,0.50,0.70
    max_papers=3
    grid_size=3
  else
    out_dir=$output_root/$variant
    log_file=$log_root/${variant}_full.log
    grid=$threshold_grid
    max_papers=0
    grid_size=91
  fi
  if run_complete "$out_dir" "$((max_papers == 0 ? 500 : max_papers))" "$grid_size"; then
    echo "[$(date -Is)] skip complete $kind tuning: $variant" | tee -a "$log_file"
    return 0
  fi
  if [[ -d "$out_dir" ]] && find "$out_dir" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite incomplete threshold output: $out_dir" >&2
    return 2
  fi
  mkdir -p "$out_dir"
  echo "[$(date -Is)] start $kind tuning: $variant" | tee "$log_file"
  "$python_bin" "$tuner" \
    --sample-jsonl "$sample_jsonl" \
    --role-descriptions-jsonl "$role_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$role_vec_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$role_vec_dir/role_description_embeddings.npy" \
    --history-author-papers-tsv "$history_author_papers" \
    --history-ids-tsv "$history_dir/history_paper_embedding_ids.tsv" \
    --history-embeddings "$history_dir/history_paper_embeddings.npy" \
    --history-paper-fos-weights-tsv "$history_fos_weights" \
    --expert-profile-dir "$expert_profile_dir" \
    --fos-map-tsv "$fos_map_tsv" \
    --taxonomy-edges "$taxonomy_edges" \
    --model-dirs "$model_dir" \
    --stage1-checkpoint "$checkpoint" \
    --threshold-grid "$grid" \
    --candidate-top-m "$candidate_top_m" \
    --selection-metric macro_f1_dedup \
    --batch-size 256 \
    --device "$device" \
    --max-papers "$max_papers" \
    --progress-every 25 \
    --out-dir "$out_dir" >>"$log_file" 2>&1
  run_complete "$out_dir" "$((max_papers == 0 ? 500 : max_papers))" "$grid_size"
  echo "[$(date -Is)] complete $kind tuning: $variant" | tee -a "$log_file"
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
  run_tuning "$record" preflight &
  pids+=("$!")
done
wait_all "${pids[@]}"

pids=()
for record in "${records[@]}"; do
  run_tuning "$record" full &
  pids+=("$!")
done
wait_all "${pids[@]}"

"$python_bin" - "$output_root" "${records[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs = []
for record in sys.argv[2:]:
    variant = record.split("|", 1)[0]
    out_dir = root / variant
    selected_path = out_dir / "best_threshold.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    selected["selection_scope"] = (
        "one global threshold selected on all 500 validation tasks for this seed-13 model variant"
    )
    selected_path.write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    runs.append(
        {
            "variant": variant,
            "output_dir": str(out_dir),
            "selected_threshold": selected["best_threshold"],
            "selection_metric": "macro_f1_dedup",
            "validation_metrics": selected["best_mean_metrics"],
        }
    )
manifest = {
    "dataset": "dblp",
    "selection_split": "validation_2018_500",
    "seed": 13,
    "threshold_scope": "one global threshold per model variant, fixed across tasks",
    "selection_metric": "macro_variable_size_f1",
    "candidate_top_m": 20,
    "threshold_grid": "0.05 through 0.95 inclusive, step 0.01",
    "test_split_used_for_selection": False,
    "runs": runs,
}
payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
(root / "manifest.json").write_text(payload, encoding="utf-8")
print(payload, end="")
PY
