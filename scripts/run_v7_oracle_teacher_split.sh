#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 exhaustive|dp train|dev|test [max_papers]" >&2
  exit 2
fi

method=$1
split=$2
max_papers=${3:-}
python_bin=${PYTHON_BIN:-python}
checkpoint=${STAGE1_CHECKPOINT:-outputs/stage1_training/minimal_tree_v3_gpt5mini_role_only_lse_mil_pu_v7_uniform_trainpool_cached_connector_max_lr3e-5_reg1e-2/checkpoints/checkpoint_epoch_0008.pt}
device=${DEVICE:-cuda:0}
start_paper=${START_PAPER:-1}
region_score_mode=${REGION_SCORE_MODE:-mean_valid}

case "$method" in
  exhaustive)
    runner=scripts/bruteforce_teacher_labels_train.py
    ;;
  dp)
    runner=scripts/generate_dp_teacher_labels_train.py
    ;;
  *)
    echo "unknown method: $method" >&2
    exit 2
    ;;
esac

case "$split" in
  train)
    default_max=5000
    sample_jsonl=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_5000.jsonl
    role_dir=outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini
    history_dir=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs
    expert_profile_dir=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
    ;;
  dev)
    default_max=500
    sample_jsonl=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_500.jsonl
    role_dir=outputs/expanded_fos_role_descriptions_minimal_tree_dev_500_v3_retrieval_gpt5mini
    history_dir=outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/test_history_paper_embeddings_inputs
    expert_profile_dir=outputs/expert_profile_cutoffs/pre_2018_for_valid_2018
    ;;
  test)
    default_max=500
    sample_jsonl=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl
    role_dir=outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini
    history_dir=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embeddings_openai
    history_author_papers=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs/author_history_papers.tsv
    history_fos_weights=outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs/history_paper_fos_weights.tsv
    expert_profile_dir=outputs/expert_profile_cutoffs/pre_2019_for_test_2019_2020
    ;;
  *)
    echo "unknown split: $split" >&2
    exit 2
    ;;
esac

max_papers=${max_papers:-$default_max}
history_author_papers=${history_author_papers:-$history_dir/author_history_papers.tsv}
history_fos_weights=${history_fos_weights:-$history_dir/history_paper_fos_weights.tsv}
out_dir=${OUT_DIR:-outputs/oracle_cut_v7_epoch8/$split/$method}
range_args=(--device "$device")
if [[ "$method" == "dp" ]]; then
  range_args+=(--start-paper "$start_paper")
fi

mkdir -p "$out_dir"
exec "$python_bin" "$runner" \
  --sample-jsonl "$sample_jsonl" \
  --role-descriptions-jsonl "$role_dir/stage1_task_node_role_descriptions.jsonl" \
  --role-ids-tsv "$role_dir/role_description_embedding_ids.tsv" \
  --role-embeddings "$role_dir/role_description_embeddings.npy" \
  --history-author-papers-tsv "$history_author_papers" \
  --history-ids-tsv "$history_dir/history_paper_embedding_ids.tsv" \
  --history-embeddings "$history_dir/history_paper_embeddings.npy" \
  --history-paper-fos-weights-tsv "$history_fos_weights" \
  --expert-profile-dir "$expert_profile_dir" \
  --stage1-checkpoint "$checkpoint" \
  --node-weight-mode max_weighted \
  --region-score-mode "$region_score_mode" \
  --max-papers "$max_papers" \
  "${range_args[@]}" \
  --out-dir "$out_dir"
