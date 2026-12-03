#!/usr/bin/env bash
set -euo pipefail

# Apply the three validation-selected global thresholds unchanged to the
# 500-task DBLP 2019 formal test split. This runner performs independent edge
# thresholding, connected components, projected Top-20 retrieval, summed
# region evidence, and Hungarian unique-owner assignment.

python_bin=${FORMAL_PYTHON:-python}
device=${FORMAL_DEVICE:-auto}
candidate_top_m=${CANDIDATE_TOP_M:-20}
evaluator=scripts/evaluate_stage2_cut_classifier_official.py

sample_jsonl=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl
history_author_papers=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs/author_history_papers.tsv
history_fos_weights=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs/history_paper_fos_weights.tsv
expert_profile_dir=outputs/expert_profile_cutoffs/pre_2019_for_test_2019_2020
fos_map_tsv=../data/dblp/FieldsOfStudy.txt
taxonomy_edges=../data/dblp/13.FieldOfStudyChildren.nt

stage2_root=outputs/stage2_training/hierarchy_aware_boundary_validation_selected_stage1_seed13/dblp
threshold_root=$stage2_root/threshold_selection_macro_variable_f1_topm${candidate_top_m}
output_root=$stage2_root/formal_test_fixed_threshold_topm${candidate_top_m}
preflight_root=cache/stage2_formal_test_fixed_threshold_topm${candidate_top_m}/dblp
log_root=logs/stage2_formal_test_fixed_threshold_topm${candidate_top_m}/dblp
mkdir -p "$output_root" "$preflight_root" "$log_root"

records=(
  "gpt5mini_multilingual_e5_epoch4|0.62|$stage2_root/gpt5mini_multilingual_e5_epoch4/hybrid_tree_clean|outputs/stage1_validation_selection/dblp_grounded_gpt5mini_multilingual_e5_large_instruct_v7_train3000/selection.json|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5|outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/test_2019_500_hist_ge5/together_intfloat_multilingual_e5_large_instruct|outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp|4"
  "gptoss20b_text_embedding3small_epoch7|0.58|$stage2_root/gptoss20b_text_embedding3small_epoch7/hybrid_tree_clean|outputs/stage1_validation_selection/dblp_grounded_gptoss20b_text_embedding3small_v7_train3000/selection.json|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5|outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embeddings_openai|7"
  "gptoss20b_multilingual_e5_epoch5|0.60|$stage2_root/gptoss20b_multilingual_e5_epoch5/hybrid_tree_clean|outputs/stage1_validation_selection/dblp_grounded_gptoss20b_multilingual_e5_large_instruct_v7_train3000/selection.json|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5|outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/test_2019_500_hist_ge5/together_intfloat_multilingual_e5_large_instruct|outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp|5"
)

selection_checkpoint() {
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
        f"expected Stage-1 epoch {expected_epoch}, found "
        f"{selection.get('best_epoch')} in {path}"
    )
checkpoint = str(selection.get("best_checkpoint") or "")
if not checkpoint:
    raise SystemExit(f"missing best_checkpoint in {path}")
print(checkpoint)
PY
}

validate_record() {
  local record=$1
  local variant threshold model_dir selection role_dir role_vec_dir history_dir expected_epoch
  IFS='|' read -r variant threshold model_dir selection role_dir role_vec_dir history_dir expected_epoch <<<"$record"
  local checkpoint
  checkpoint=$(selection_checkpoint "$selection" "$expected_epoch")
  local best_threshold_file=$threshold_root/$variant/best_threshold.json
  local required=(
    "$sample_jsonl"
    "$history_author_papers"
    "$history_fos_weights"
    "$expert_profile_dir"
    "$fos_map_tsv"
    "$taxonomy_edges"
    "$evaluator"
    "$model_dir/run_config.json"
    "$model_dir/best_model.pt"
    "$selection"
    "$checkpoint"
    "$best_threshold_file"
    "$role_dir/stage1_task_node_role_descriptions.jsonl"
    "$role_vec_dir/role_description_embedding_ids.tsv"
    "$role_vec_dir/role_description_embeddings.npy"
    "$history_dir/history_paper_embedding_ids.tsv"
    "$history_dir/history_paper_embeddings.npy"
  )
  local path
  for path in "${required[@]}"; do
    if [[ ! -e "$path" ]]; then
      echo "missing formal-test input for $variant: $path" >&2
      return 2
    fi
  done
  "$python_bin" - "$best_threshold_file" "$threshold" <<'PY'
import json
import math
import sys
from pathlib import Path

selected = float(
    json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["best_threshold"]
)
expected = float(sys.argv[2])
if not math.isclose(selected, expected, rel_tol=0.0, abs_tol=1e-12):
    raise SystemExit(
        f"fixed threshold mismatch: manifest={selected}, runner={expected}"
    )
PY
}

run_complete() {
  local out_dir=$1
  local expected_papers=$2
  local expected_threshold=$3
  [[ -f "$out_dir/metrics_summary.tsv" \
    && -f "$out_dir/per_task_metrics.tsv" \
    && -f "$out_dir/native_size_predictions.jsonl" \
    && -f "$out_dir/run_config.json" ]] || return 1
  "$python_bin" - "$out_dir" "$expected_papers" "$expected_threshold" "$candidate_top_m" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
expected_papers = int(sys.argv[2])
expected_threshold = float(sys.argv[3])
expected_top_m = int(sys.argv[4])
with (out_dir / "metrics_summary.tsv").open(
    "r", encoding="utf-8", newline=""
) as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))
with (out_dir / "per_task_metrics.tsv").open(
    "r", encoding="utf-8", newline=""
) as handle:
    task_rows = list(csv.DictReader(handle, delimiter="\t"))
prediction_rows = [
    json.loads(line)
    for line in (out_dir / "native_size_predictions.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]
config = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
ok = (
    len(rows) == 1
    and int(rows[0]["papers"]) == expected_papers
    and len(task_rows) == expected_papers
    and len(prediction_rows) == expected_papers
    and len({row["paper_id"] for row in prediction_rows}) == expected_papers
    and int(rows[0]["incomplete_papers"]) == 0
    and int(rows[0]["incomplete_regions"]) == 0
    and int(rows[0]["candidate_top_m"]) == expected_top_m
    and math.isclose(
        float(rows[0]["cut_threshold"]),
        expected_threshold,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    and math.isclose(
        float(config["threshold"]),
        expected_threshold,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    and int(config["candidate_top_m"]) == expected_top_m
    and config["assignment_aware"] is False
    and config["region_score_mode"] == "sum"
)
raise SystemExit(0 if ok else 1)
PY
}

run_inference() {
  local record=$1
  local kind=$2
  local variant threshold model_dir selection role_dir role_vec_dir history_dir expected_epoch
  IFS='|' read -r variant threshold model_dir selection role_dir role_vec_dir history_dir expected_epoch <<<"$record"
  local checkpoint out_dir log_file max_papers expected_papers
  checkpoint=$(selection_checkpoint "$selection" "$expected_epoch")
  if [[ "$kind" == preflight ]]; then
    out_dir=$preflight_root/$variant
    log_file=$log_root/${variant}_preflight.log
    max_papers=3
    expected_papers=3
  else
    out_dir=$output_root/$variant
    log_file=$log_root/${variant}_full.log
    max_papers=0
    expected_papers=500
  fi
  if run_complete "$out_dir" "$expected_papers" "$threshold"; then
    echo "[$(date -Is)] skip complete $kind inference: $variant" | tee -a "$log_file"
    return 0
  fi
  if [[ -d "$out_dir" ]] && find "$out_dir" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite incomplete formal-test output: $out_dir" >&2
    return 2
  fi
  mkdir -p "$out_dir"
  echo "[$(date -Is)] start $kind inference: $variant threshold=$threshold" | tee "$log_file"
  "$python_bin" "$evaluator" \
    --split-label formal_test_2019_500 \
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
    --model-dir "$model_dir" \
    --stage1-checkpoint "$checkpoint" \
    --threshold "$threshold" \
    --candidate-top-m "$candidate_top_m" \
    --node-weight-mode max_weighted \
    --batch-size 256 \
    --device "$device" \
    --max-papers "$max_papers" \
    --progress-every 25 \
    --out-dir "$out_dir" >>"$log_file" 2>&1
  run_complete "$out_dir" "$expected_papers" "$threshold"
  echo "[$(date -Is)] complete $kind inference: $variant" | tee -a "$log_file"
}

for record in "${records[@]}"; do
  validate_record "$record"
done

for record in "${records[@]}"; do
  run_inference "$record" preflight
done

for record in "${records[@]}"; do
  run_inference "$record" full
done

"$python_bin" - "$output_root" "${records[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs = []
for record in sys.argv[2:]:
    (
        variant,
        threshold,
        model_dir,
        selection,
        role_dir,
        role_vec_dir,
        history_dir,
        stage1_epoch,
    ) = record.split("|")
    with (root / variant / "metrics_summary.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        metrics = next(csv.DictReader(handle, delimiter="\t"))
    runs.append(
        {
            "variant": variant,
            "fixed_threshold": float(threshold),
            "threshold_selected_on": "validation_2018_500_macro_variable_size_f1",
            "stage1_epoch": int(stage1_epoch),
            "stage1_selection": selection,
            "stage2_model_dir": model_dir,
            "role_dir": role_dir,
            "role_vector_dir": role_vec_dir,
            "history_embedding_dir": history_dir,
            "formal_test_output_dir": str(root / variant),
            "formal_test_metrics": metrics,
        }
    )
manifest = {
    "dataset": "dblp",
    "formal_test_split": "test_2019_500_hist_ge5",
    "formal_test_tasks": 500,
    "seed": 13,
    "test_time_parameter_tuning": False,
    "candidate_top_m": 20,
    "node_weight_mode": "max_weighted",
    "decoder": (
        "independent fixed-threshold edge cuts; connected components; "
        "summed region evidence; Hungarian unique-owner assignment"
    ),
    "runs": runs,
}
payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
(root / "inference_manifest.json").write_text(payload, encoding="utf-8")
print(payload, end="")
PY

