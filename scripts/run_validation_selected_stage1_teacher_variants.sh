#!/usr/bin/env bash
set -euo pipefail

# Generate exact train teacher labels for the three additional DBLP Stage-1
# variants selected on the 2018 validation split. The canonical objective is
# exhaustive K-1 edge-cut enumeration plus Hungarian region-owner assignment.

python_bin=${TEACHER_PYTHON:-python}
max_papers=${MAX_PAPERS:-3000}
preflight_papers=${PREFLIGHT_PAPERS:-3}
wait_for_existing=${WAIT_FOR_EXISTING_TEACHER_JOBS:-0}
poll_seconds=${WAIT_POLL_SECONDS:-30}
parallel_jobs=${PARALLEL_JOBS:-3}

sample_jsonl=outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl
history_author_papers=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/author_history_papers.tsv
history_fos_weights=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_fos_weights.tsv
expert_profile_dir=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
fos_map_tsv=../data/dblp/FieldsOfStudy.txt
taxonomy_edges=../data/dblp/13.FieldOfStudyChildren.nt
runner=scripts/bruteforce_teacher_labels_train.py

output_root=outputs/oracle_cut_validation_selected_stage1/dblp
preflight_root=cache/oracle_cut_validation_selected_stage1_preflight/dblp
log_root=logs/oracle_cut_validation_selected_stage1/dblp
mkdir -p "$output_root" "$preflight_root" "$log_root"

variants=(
  gpt5mini_multilingual_e5_epoch4
  gptoss20b_text_embedding3small_epoch7
  gptoss20b_multilingual_e5_epoch5
)

selection_path() {
  case "$1" in
    gpt5mini_multilingual_e5_epoch4)
      echo outputs/stage1_validation_selection/dblp_grounded_gpt5mini_multilingual_e5_large_instruct_v7_train3000/selection.json
      ;;
    gptoss20b_text_embedding3small_epoch7)
      echo outputs/stage1_validation_selection/dblp_grounded_gptoss20b_text_embedding3small_v7_train3000/selection.json
      ;;
    gptoss20b_multilingual_e5_epoch5)
      echo outputs/stage1_validation_selection/dblp_grounded_gptoss20b_multilingual_e5_large_instruct_v7_train3000/selection.json
      ;;
    *)
      echo "unknown variant: $1" >&2
      return 2
      ;;
  esac
}

role_dir() {
  case "$1" in
    gpt5mini_multilingual_e5_epoch4)
      echo outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000
      ;;
    gptoss20b_text_embedding3small_epoch7|gptoss20b_multilingual_e5_epoch5)
      echo outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000
      ;;
  esac
}

role_embedding_dir() {
  case "$1" in
    gpt5mini_multilingual_e5_epoch4)
      echo outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/together_intfloat_multilingual_e5_large_instruct
      ;;
    gptoss20b_text_embedding3small_epoch7)
      echo outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000
      ;;
    gptoss20b_multilingual_e5_epoch5)
      echo outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000/together_intfloat_multilingual_e5_large_instruct
      ;;
  esac
}

history_embedding_dir() {
  case "$1" in
    gpt5mini_multilingual_e5_epoch4|gptoss20b_multilingual_e5_epoch5)
      echo outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp
      ;;
    gptoss20b_text_embedding3small_epoch7)
      echo outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs
      ;;
  esac
}

expected_epoch() {
  case "$1" in
    gpt5mini_multilingual_e5_epoch4) echo 4 ;;
    gptoss20b_text_embedding3small_epoch7) echo 7 ;;
    gptoss20b_multilingual_e5_epoch5) echo 5 ;;
  esac
}

selected_checkpoint() {
  local selection=$1
  local expected=$2
  "$python_bin" - "$selection" "$expected" <<'PY'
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

validate_inputs() {
  local variant=$1
  local selection role_text_dir role_vec_dir history_vec_dir checkpoint
  selection=$(selection_path "$variant")
  role_text_dir=$(role_dir "$variant")
  role_vec_dir=$(role_embedding_dir "$variant")
  history_vec_dir=$(history_embedding_dir "$variant")
  checkpoint=$(selected_checkpoint "$selection" "$(expected_epoch "$variant")")

  local required=(
    "$sample_jsonl"
    "$selection"
    "$role_text_dir/stage1_task_node_role_descriptions.jsonl"
    "$role_vec_dir/role_description_embedding_ids.tsv"
    "$role_vec_dir/role_description_embeddings.npy"
    "$history_author_papers"
    "$history_vec_dir/history_paper_embedding_ids.tsv"
    "$history_vec_dir/history_paper_embeddings.npy"
    "$history_fos_weights"
    "$expert_profile_dir"
    "$fos_map_tsv"
    "$taxonomy_edges"
    "$checkpoint"
    "$runner"
  )
  local path
  for path in "${required[@]}"; do
    if [[ ! -e "$path" ]]; then
      echo "missing required input for $variant: $path" >&2
      return 2
    fi
  done
}

is_complete() {
  local out_dir=$1
  local expected_count=$2
  local expected_checkpoint=$3
  [[ -f "$out_dir/run_config.json" ]] || return 1
  "$python_bin" - "$out_dir/run_config.json" "$expected_count" "$expected_checkpoint" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected_count = int(sys.argv[2])
expected_checkpoint = sys.argv[3]
ok = (
    int(config.get("papers_requested", -1)) == expected_count
    and config.get("stage1_checkpoint") == expected_checkpoint
    and config.get("score_space") == "stage1_projected_cosine"
    and config.get("node_weight_mode") == "max_weighted"
    and config.get("region_score_mode") == "mean_all"
)
raise SystemExit(0 if ok else 1)
PY
}

run_labels() {
  local variant=$1
  local paper_count=$2
  local out_dir=$3
  local log_file=$4
  local selection role_text_dir role_vec_dir history_vec_dir checkpoint
  selection=$(selection_path "$variant")
  role_text_dir=$(role_dir "$variant")
  role_vec_dir=$(role_embedding_dir "$variant")
  history_vec_dir=$(history_embedding_dir "$variant")
  checkpoint=$(selected_checkpoint "$selection" "$(expected_epoch "$variant")")

  if is_complete "$out_dir" "$paper_count" "$checkpoint"; then
    echo "[$(date -Is)] skip complete $variant ($paper_count papers): $out_dir" | tee -a "$log_file"
    return 0
  fi
  if [[ -d "$out_dir" ]] && find "$out_dir" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite incomplete output: $out_dir" >&2
    return 2
  fi
  mkdir -p "$out_dir"

  echo "[$(date -Is)] start $variant ($paper_count papers)" | tee "$log_file"
  "$python_bin" "$runner" \
    --sample-jsonl "$sample_jsonl" \
    --role-descriptions-jsonl "$role_text_dir/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "$role_vec_dir/role_description_embedding_ids.tsv" \
    --role-embeddings "$role_vec_dir/role_description_embeddings.npy" \
    --history-author-papers-tsv "$history_author_papers" \
    --history-ids-tsv "$history_vec_dir/history_paper_embedding_ids.tsv" \
    --history-embeddings "$history_vec_dir/history_paper_embeddings.npy" \
    --history-paper-fos-weights-tsv "$history_fos_weights" \
    --expert-profile-dir "$expert_profile_dir" \
    --fos-map-tsv "$fos_map_tsv" \
    --taxonomy-edges "$taxonomy_edges" \
    --stage1-checkpoint "$checkpoint" \
    --device cpu \
    --node-weight-mode max_weighted \
    --region-score-mode mean_all \
    --max-papers "$paper_count" \
    --out-dir "$out_dir" >>"$log_file" 2>&1
  is_complete "$out_dir" "$paper_count" "$checkpoint"
  echo "[$(date -Is)] complete $variant ($paper_count papers)" | tee -a "$log_file"
}

if [[ "$wait_for_existing" == 1 ]]; then
  while pgrep -f '[g]enerate_dp_teacher_labels_train.py|[b]ruteforce_teacher_labels_train.py' >/dev/null; do
    echo "[$(date -Is)] waiting for existing teacher-label processes"
    sleep "$poll_seconds"
  done
fi

for variant in "${variants[@]}"; do
  validate_inputs "$variant"
done

# Small exact runs catch mismatched role/history embedding spaces and projector
# dimensions before the three full jobs are started.
for variant in "${variants[@]}"; do
  run_labels \
    "$variant" \
    "$preflight_papers" \
    "$preflight_root/$variant/exhaustive_mean_all_${preflight_papers}" \
    "$log_root/${variant}_preflight_${preflight_papers}.log"
done

active=0
pids=()
for variant in "${variants[@]}"; do
  run_labels \
    "$variant" \
    "$max_papers" \
    "$output_root/$variant/train_3000/exhaustive_mean_all" \
    "$log_root/${variant}_train_${max_papers}.log" &
  pids+=("$!")
  active=$((active + 1))
  if (( active >= parallel_jobs )); then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
    active=$((active - 1))
  fi
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status != 0 )); then
  exit "$status"
fi

"$python_bin" - "$output_root" "${variants[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
variants = sys.argv[2:]
runs = []
for variant in variants:
    run_dir = root / variant / "train_3000" / "exhaustive_mean_all"
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    runs.append(
        {
            "variant": variant,
            "output_dir": str(run_dir),
            "stage1_checkpoint": config["stage1_checkpoint"],
            "stage1_checkpoint_sha256": config["stage1_checkpoint_sha256"],
            "papers_requested": config["papers_requested"],
            "papers_completed": config["papers_completed"],
            "papers_invalid_or_skipped": config["papers_invalid_or_skipped"],
            "total_combinations": config["total_combinations"],
            "score_space": config["score_space"],
            "node_weight_mode": config["node_weight_mode"],
            "region_score_mode": config["region_score_mode"],
        }
    )

manifest = {
    "dataset": "dblp",
    "split": "train_3000",
    "teacher_method": "exhaustive_edge_cut_enumeration_plus_hungarian",
    "runs": runs,
}
payload = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
(root / "manifest.json").write_text(payload, encoding="utf-8")
print(payload, end="")
PY
