#!/usr/bin/env bash

# Train one GPT-OSS-20B grounded-role Stage-1 model.
# Usage: run_stage1_v7_gptoss20b_grounded_train3000.sh <dblp|uspto> <openai|e5>

set -euo pipefail

domain="${1:?usage: $0 <dblp|uspto> <openai|e5>}"
embedding="${2:?usage: $0 <dblp|uspto> <openai|e5>}"
stage1_python="${STAGE1_PYTHON:-python}"
stage1_epochs="${STAGE1_EPOCHS:-10}"
stage1_device="${STAGE1_DEVICE:-cuda}"
stage1_batch_size="${STAGE1_BATCH_SIZE:-8}"

case "${embedding}" in
  openai)
    projection_dim=1536
    embedding_label="text_embedding3small"
    role_embedding_suffix=""
    ;;
  e5)
    projection_dim=1024
    embedding_label="multilingual_e5_large_instruct"
    role_embedding_suffix="together_intfloat_multilingual_e5_large_instruct/"
    ;;
  *)
    echo "unsupported embedding: ${embedding} (expected openai or e5)" >&2
    exit 2
    ;;
esac

case "${domain}" in
  dblp)
    role_dir="outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000"
    train_sample_jsonl="outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl"
    history_author_papers_tsv="outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/author_history_papers.tsv"
    history_paper_fos_weights_tsv="outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_fos_weights.tsv"
    expert_profile_dir="outputs/expert_profile_cutoffs/pre_2018_for_valid_2018"
    fos_map_tsv="../data/dblp/FieldsOfStudy.txt"
    taxonomy_edges="../data/dblp/13.FieldOfStudyChildren.nt"
    negative_schedule_npz="outputs/stage1_grounded_ancestor_owned_inputs/dblp/negative_schedule_v7_global_b128_e10_seed13/negative_schedule.npz"
    prox_threshold="0.0072906401170704412"
    if [[ "${embedding}" == "openai" ]]; then
      history_ids_tsv="outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_embedding_ids.tsv"
      history_embeddings_npy="outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_embeddings.npy"
    else
      history_ids_tsv="outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp/history_paper_embedding_ids.tsv"
      history_embeddings_npy="outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp/history_paper_embeddings.npy"
    fi
    ;;
  uspto)
    role_dir="outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned/train_3000"
    train_sample_jsonl="outputs/stage1_grounded_ancestor_owned_inputs/uspto/train_3000.jsonl"
    history_author_papers_tsv="outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/author_history_papers.tsv"
    history_paper_fos_weights_tsv="outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/history_paper_fos_weights.tsv"
    expert_profile_dir="outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs"
    fos_map_tsv="outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/cpc_node_map.tsv"
    taxonomy_edges="outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs/cpc_taxonomy_edges.tsv"
    negative_schedule_npz="outputs/stage1_grounded_ancestor_owned_inputs/uspto/negative_schedule_v7_global_b128_e10_seed13/negative_schedule.npz"
    prox_threshold="0.03625696543932852"
    if [[ "${embedding}" == "openai" ]]; then
      history_ids_tsv="outputs/uspto_role_temporal_splits_with_abstracts/history_embeddings_openai/history_paper_embedding_ids.tsv"
      history_embeddings_npy="outputs/uspto_role_temporal_splits_with_abstracts/history_embeddings_openai/history_paper_embeddings.npy"
    else
      history_ids_tsv="outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/uspto/history_paper_embedding_ids.tsv"
      history_embeddings_npy="outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/uspto/history_paper_embeddings.npy"
    fi
    ;;
  *)
    echo "unsupported domain: ${domain} (expected dblp or uspto)" >&2
    exit 2
    ;;
esac

out_dir="${STAGE1_OUT_DIR:-outputs/stage1_training/${domain}_grounded_ancestor_owned_gptoss20b_${embedding_label}_v7_global_b128_train3000_seed13}"

exec "${stage1_python}" scripts/train_stage1.py \
  --train-sample-jsonl "${train_sample_jsonl}" \
  --train-role-descriptions-jsonl \
  "${role_dir}/stage1_task_node_role_descriptions.jsonl" \
  --train-role-ids-tsv \
  "${role_dir}/${role_embedding_suffix}role_description_embedding_ids.tsv" \
  --train-role-embeddings \
  "${role_dir}/${role_embedding_suffix}role_description_embeddings.npy" \
  --train-history-author-papers-tsv "${history_author_papers_tsv}" \
  --train-history-ids-tsv "${history_ids_tsv}" \
  --train-history-embeddings "${history_embeddings_npy}" \
  --train-history-paper-fos-weights-tsv "${history_paper_fos_weights_tsv}" \
  --train-expert-profile-dir "${expert_profile_dir}" \
  --train-fos-map-tsv "${fos_map_tsv}" \
  --taxonomy-edges "${taxonomy_edges}" \
  --negative-schedule-npz "${negative_schedule_npz}" \
  --prox-threshold "${prox_threshold}" \
  --skip-dev \
  --skip-official-test \
  --node-link-mode minimal_tree \
  --node-weight-mode max_weighted \
  --negative-mode v7 \
  --negative-pool-mode global \
  --global-negative-sample-size 128 \
  --projection-dim "${projection_dim}" \
  --init-mode identity \
  --freeze-expert-proj \
  --identity-reg 0.01 \
  --tau 0.07 \
  --tau-m 0.1 \
  --w-near 0.1 \
  --w-far 1.0 \
  --prox-beta 5 \
  --prox-bias 1 \
  --lr 3e-5 \
  --weight-decay 1e-4 \
  --batch-size "${stage1_batch_size}" \
  --epochs "${stage1_epochs}" \
  --seed 13 \
  --device "${stage1_device}" \
  --out-dir "${out_dir}"
