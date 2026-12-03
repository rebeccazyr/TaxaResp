#!/usr/bin/env bash
set -euo pipefail

domain="${1:?usage: $0 <dblp|uspto>}"
stage1_python="${STAGE1_PYTHON:-python}"
stage1_epochs="${STAGE1_EPOCHS:-10}"
stage1_device="${STAGE1_DEVICE:-cuda}"
stage1_objective_mode="${STAGE1_OBJECTIVE_MODE:-configured}"
stage1_positive_pool_mode="${STAGE1_POSITIVE_POOL_MODE:-mil}"
stage1_negative_reliability_mode="${STAGE1_NEGATIVE_RELIABILITY_MODE:-citation_pu}"
stage1_expert_profile_mode="${STAGE1_EXPERT_PROFILE_MODE:-node_conditioned}"

common_args=(
  --skip-dev
  --skip-official-test
  --node-link-mode minimal_tree
  --node-weight-mode max_weighted
  --expert-profile-mode "$stage1_expert_profile_mode"
  --negative-mode v7
  --negative-pool-mode global
  --global-negative-sample-size 128
  --projection-dim 1536
  --init-mode identity
  --freeze-expert-proj
  --identity-reg 0.01
  --tau 0.07
  --tau-m 0.1
  --objective-mode "$stage1_objective_mode"
  --positive-pool-mode "$stage1_positive_pool_mode"
  --negative-reliability-mode "$stage1_negative_reliability_mode"
  --w-near 0.1
  --w-far 1.0
  --prox-beta 5
  --prox-bias 1
  --lr 3e-5
  --weight-decay 1e-4
  --batch-size 8
  --epochs "$stage1_epochs"
  --seed 13
  --device "$stage1_device"
)

case "$domain" in
  dblp)
    out_dir="${STAGE1_OUT_DIR:-outputs/stage1_training/dblp_grounded_ancestor_owned_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13}"
    role_dir="${STAGE1_ROLE_DIR:-outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000}"
    exec "$stage1_python" scripts/train_stage1.py \
      --train-sample-jsonl outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl \
      --train-role-descriptions-jsonl "$role_dir/stage1_task_node_role_descriptions.jsonl" \
      --train-role-ids-tsv "$role_dir/role_description_embedding_ids.tsv" \
      --train-role-embeddings "$role_dir/role_description_embeddings.npy" \
      --train-history-author-papers-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/author_history_papers.tsv \
      --train-history-ids-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_embedding_ids.tsv \
      --train-history-embeddings outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_embeddings.npy \
      --train-history-paper-fos-weights-tsv outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_fos_weights.tsv \
      --train-expert-profile-dir outputs/expert_profile_cutoffs/pre_2018_for_valid_2018 \
      --train-fos-map-tsv ../data/dblp/FieldsOfStudy.txt \
      --taxonomy-edges ../data/dblp/13.FieldOfStudyChildren.nt \
      --negative-schedule-npz outputs/stage1_grounded_ancestor_owned_inputs/dblp/negative_schedule_v7_global_b128_e10_seed13/negative_schedule.npz \
      --prox-threshold 0.0072906401170704412 \
      --out-dir "$out_dir" \
      "${common_args[@]}"
    ;;
  uspto)
    out_dir="${STAGE1_OUT_DIR:-outputs/stage1_training/uspto_grounded_ancestor_owned_gpt5mini_text_embedding3small_v7_global_b128_train3000_seed13}"
    exec "$stage1_python" scripts/train_stage1.py \
      --train-sample-jsonl outputs/stage1_grounded_ancestor_owned_inputs/uspto/train_3000.jsonl \
      --train-role-descriptions-jsonl outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/stage1_task_node_role_descriptions.jsonl \
      --train-role-ids-tsv outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/role_description_embedding_ids.tsv \
      --train-role-embeddings outputs/uspto_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/role_description_embeddings.npy \
      --train-history-author-papers-tsv outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/author_history_papers.tsv \
      --train-history-ids-tsv outputs/uspto_role_temporal_splits_with_abstracts/history_embeddings_openai/history_paper_embedding_ids.tsv \
      --train-history-embeddings outputs/uspto_role_temporal_splits_with_abstracts/history_embeddings_openai/history_paper_embeddings.npy \
      --train-history-paper-fos-weights-tsv outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/history_paper_fos_weights.tsv \
      --train-expert-profile-dir outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs \
      --train-fos-map-tsv outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/cpc_node_map.tsv \
      --taxonomy-edges outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/cpc_taxonomy_edges.tsv \
      --negative-schedule-npz outputs/stage1_grounded_ancestor_owned_inputs/uspto/negative_schedule_v7_global_b128_e10_seed13/negative_schedule.npz \
      --prox-threshold 0.03625696543932852 \
      --out-dir "$out_dir" \
      "${common_args[@]}"
    ;;
  *)
    echo "unsupported domain: $domain (expected dblp or uspto)" >&2
    exit 2
    ;;
esac
