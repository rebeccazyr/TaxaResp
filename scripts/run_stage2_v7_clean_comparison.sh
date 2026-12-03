#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
device=${DEVICE:-auto}
seed=${SEED:-13}
epochs=${EPOCHS:-10}
batch_size=${BATCH_SIZE:-128}
hidden_dim=${HIDDEN_DIM:-256}
tree_passes=${TREE_PASSES:-2}
max_edges=${MAX_EDGES:-0}

train_role_dir=outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini
dev_role_dir=outputs/expanded_fos_role_descriptions_minimal_tree_dev_500_v3_retrieval_gpt5mini
teacher_root=${TEACHER_ROOT:-outputs/oracle_cut_v7_epoch8}
train_labels=$teacher_root/train/exhaustive/edge_labels.tsv
dev_labels=$teacher_root/dev/exhaustive/edge_labels.tsv
out_root=${OUT_ROOT:-outputs/stage2_training/v7_epoch8_clean_seed${seed}}

required_paths=(
  "$train_role_dir/stage1_task_node_role_descriptions.jsonl"
  "$train_role_dir/role_description_embedding_ids.tsv"
  "$train_role_dir/role_description_embeddings.npy"
  "$dev_role_dir/stage1_task_node_role_descriptions.jsonl"
  "$dev_role_dir/role_description_embedding_ids.tsv"
  "$dev_role_dir/role_description_embeddings.npy"
  "$train_labels"
  "$dev_labels"
)
for path in "${required_paths[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "missing_required_path: $path" >&2
    exit 2
  fi
done

common_args=(
  --role-descriptions-jsonl "$train_role_dir/stage1_task_node_role_descriptions.jsonl"
  --role-ids-tsv "$train_role_dir/role_description_embedding_ids.tsv"
  --role-embeddings "$train_role_dir/role_description_embeddings.npy"
  --edge-labels-tsv "$train_labels"
  --dev-role-descriptions-jsonl "$dev_role_dir/stage1_task_node_role_descriptions.jsonl"
  --dev-role-ids-tsv "$dev_role_dir/role_description_embedding_ids.tsv"
  --dev-role-embeddings "$dev_role_dir/role_description_embeddings.npy"
  --dev-edge-labels-tsv "$dev_labels"
  --hidden-dim "$hidden_dim"
  --dropout 0.1
  --lr 0.001
  --weight-decay 0.0001
  --batch-size "$batch_size"
  --epochs "$epochs"
  --seed "$seed"
  --device "$device"
  --max-edges "$max_edges"
  --threshold 0.5
)

"$python_bin" scripts/train_stage2_cut_classifier.py \
  "${common_args[@]}" \
  --model-type edge_mlp_clean \
  --out-dir "$out_root/edge_mlp_clean"

"$python_bin" scripts/train_stage2_cut_classifier.py \
  "${common_args[@]}" \
  --model-type hybrid_tree_clean \
  --tree-passes "$tree_passes" \
  --out-dir "$out_root/tree_enhanced_clean"

echo "comparison_out_root=$out_root"
