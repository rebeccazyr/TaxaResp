#!/usr/bin/env bash
set -euo pipefail

stage1_python="${STAGE1_PYTHON:-python}"
stage1_epochs="${STAGE1_EPOCHS:-10}"
stage1_device="${STAGE1_DEVICE:-cuda}"
stage1_batch_size="${STAGE1_BATCH_SIZE:-8}"
out_dir="${STAGE1_OUT_DIR:-outputs/stage1_training/dblp_grounded_ancestor_owned_gpt5mini_multilingual_e5_large_instruct_v7_global_b128_train3000_seed13}"

exec "$stage1_python" scripts/train_stage1.py \
  --train-sample-jsonl \
  outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl \
  --train-role-descriptions-jsonl \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/stage1_task_node_role_descriptions.jsonl \
  --train-role-ids-tsv \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/together_intfloat_multilingual_e5_large_instruct/role_description_embedding_ids.tsv \
  --train-role-embeddings \
  outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000/together_intfloat_multilingual_e5_large_instruct/role_description_embeddings.npy \
  --train-history-author-papers-tsv \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/author_history_papers.tsv \
  --train-history-ids-tsv \
  outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp/history_paper_embedding_ids.tsv \
  --train-history-embeddings \
  outputs/grounded_ancestor_owned_history_embeddings/together_intfloat_multilingual_e5_large_instruct/dblp/history_paper_embeddings.npy \
  --train-history-paper-fos-weights-tsv \
  outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/train_history_paper_embeddings_inputs/history_paper_fos_weights.tsv \
  --train-expert-profile-dir \
  outputs/expert_profile_cutoffs/pre_2018_for_valid_2018 \
  --train-fos-map-tsv ../data/dblp/FieldsOfStudy.txt \
  --taxonomy-edges ../data/dblp/13.FieldOfStudyChildren.nt \
  --negative-schedule-npz \
  outputs/stage1_grounded_ancestor_owned_inputs/dblp/negative_schedule_v7_global_b128_e10_seed13/negative_schedule.npz \
  --prox-threshold 0.0072906401170704412 \
  --skip-dev \
  --skip-official-test \
  --node-link-mode minimal_tree \
  --node-weight-mode max_weighted \
  --negative-mode v7 \
  --negative-pool-mode global \
  --global-negative-sample-size 128 \
  --projection-dim 1024 \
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
  --batch-size "$stage1_batch_size" \
  --epochs "$stage1_epochs" \
  --seed 13 \
  --device "$stage1_device" \
  --out-dir "$out_dir"
