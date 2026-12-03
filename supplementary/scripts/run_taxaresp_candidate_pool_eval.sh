#!/usr/bin/env bash
set -euo pipefail

mode="${1:---preflight}"
if [[ "${mode}" != "--preflight" && "${mode}" != "--full" ]]; then
  echo "Usage: $0 [--preflight|--full]" >&2
  exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kdd_root="${OPENTF_KDD_ROOT:-${repo_root}}"
python_bin="${TAXARESP_PYTHON:-python3}"
adapter="${repo_root}/supplementary/scripts/evaluate_taxaresp_candidate_pool.py"
embedding_dir="${repo_root}/outputs/candidate_pool_experiment/history_embeddings_openai_union"

sample_jsonl="${kdd_root}/outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl"
role_dir="${kdd_root}/outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini"
model_dir="${kdd_root}/outputs/stage2_training/hybrid_tree_clean_train5000_gpt5mini_untrained_seed13"
stage1_checkpoint="${kdd_root}/cache/stage1_projection_epoch3/checkpoint_epoch_0003.pt"
expert_profile_dir="${kdd_root}/outputs/expert_profile_cutoffs/pre_2019_for_test_2019_2020"
fos_map_tsv="${kdd_root}/../data/dblp/FieldsOfStudy.txt"
taxonomy_edges="${kdd_root}/../data/dblp/13.FieldOfStudyChildren.nt"

if [[ "${mode}" == "--preflight" ]]; then
  max_papers=3
  output_root="${repo_root}/outputs/candidate_pool_experiment/taxaresp_preflight"
else
  max_papers=0
  output_root="${repo_root}/outputs/candidate_pool_experiment/taxaresp_results"
fi

records=(
  "pre2019_sampled_10k|${repo_root}/outputs/candidate_pool_experiment/pre2019_sampled_10k/candidate_pool.tsv|${repo_root}/outputs/candidate_pool_experiment/pre2019_sampled_10k/pre19_expert_history_inputs/author_history_papers.tsv|${repo_root}/outputs/candidate_pool_experiment/pre2019_sampled_10k/pre19_expert_history_inputs/history_paper_fos_weights.tsv"
  "gt_coverage_30_10k|${repo_root}/outputs/candidate_pool_experiment/gt_coverage_30_10k/candidate_pool.tsv|${repo_root}/outputs/candidate_pool_experiment/gt_coverage_30_10k/expert_history_inputs/author_history_papers.tsv|${repo_root}/outputs/candidate_pool_experiment/coverage_sensitivity/shared_history_inputs/history_paper_fos_weights.tsv"
  "gt_coverage_50_10k|${repo_root}/outputs/candidate_pool_experiment/gt_coverage_50_10k/candidate_pool.tsv|${repo_root}/outputs/candidate_pool_experiment/gt_coverage_50_10k/expert_history_inputs/author_history_papers.tsv|${repo_root}/outputs/candidate_pool_experiment/coverage_sensitivity/shared_history_inputs/history_paper_fos_weights.tsv"
  "gt_coverage_70_10k|${repo_root}/outputs/candidate_pool_experiment/gt_coverage_70_10k/candidate_pool.tsv|${repo_root}/outputs/candidate_pool_experiment/gt_coverage_70_10k/expert_history_inputs/author_history_papers.tsv|${repo_root}/outputs/candidate_pool_experiment/coverage_sensitivity/shared_history_inputs/history_paper_fos_weights.tsv"
  "gt_covered_matched_10k|${repo_root}/outputs/candidate_pool_experiment/gt_covered_matched_10k/candidate_pool.tsv|${repo_root}/outputs/candidate_pool_experiment/gt_covered_matched_10k/gt_cover_expert_history_inputs/author_history_papers.tsv|${repo_root}/outputs/candidate_pool_experiment/gt_covered_matched_10k/gt_cover_expert_history_inputs/history_paper_fos_weights.tsv"
)

required=(
  "${adapter}"
  "${embedding_dir}/history_paper_embedding_ids.tsv"
  "${embedding_dir}/history_paper_embeddings.npy"
  "${sample_jsonl}"
  "${role_dir}/stage1_task_node_role_descriptions.jsonl"
  "${role_dir}/role_description_embedding_ids.tsv"
  "${role_dir}/role_description_embeddings.npy"
  "${model_dir}/best_model.pt"
  "${model_dir}/run_config.json"
  "${stage1_checkpoint}"
  "${expert_profile_dir}"
  "${fos_map_tsv}"
  "${taxonomy_edges}"
)
for path in "${required[@]}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 2
  fi
done

mkdir -p "${output_root}"
for record in "${records[@]}"; do
  IFS='|' read -r label candidate_pool author_history fos_weights <<<"${record}"
  for path in "${candidate_pool}" "${author_history}" "${fos_weights}"; do
    if [[ ! -f "${path}" ]]; then
      echo "Missing pool input: ${path}" >&2
      echo "Run scripts/build_candidate_pool_coverage_sensitivity.py first." >&2
      exit 2
    fi
  done
  output_dir="${output_root}/${label}"
  if [[ -e "${output_dir}/metrics_summary.tsv" ]]; then
    echo "Skip completed ${mode}: ${label}"
    continue
  fi
  if [[ -d "${output_dir}" ]] && find "${output_dir}" -mindepth 1 -print -quit | grep -q .; then
    echo "Refusing to overwrite non-empty incomplete output: ${output_dir}" >&2
    exit 2
  fi
  mkdir -p "${output_dir}"
  echo "Start ${mode}: ${label}"
  "${python_bin}" "${adapter}" \
    --candidate-pool-tsv "${candidate_pool}" \
    --kdd-root "${kdd_root}" \
    --split-label "candidate_pool_${label}" \
    --sample-jsonl "${sample_jsonl}" \
    --role-descriptions-jsonl "${role_dir}/stage1_task_node_role_descriptions.jsonl" \
    --role-ids-tsv "${role_dir}/role_description_embedding_ids.tsv" \
    --role-embeddings "${role_dir}/role_description_embeddings.npy" \
    --history-author-papers-tsv "${author_history}" \
    --history-ids-tsv "${embedding_dir}/history_paper_embedding_ids.tsv" \
    --history-embeddings "${embedding_dir}/history_paper_embeddings.npy" \
    --history-paper-fos-weights-tsv "${fos_weights}" \
    --expert-profile-dir "${expert_profile_dir}" \
    --fos-map-tsv "${fos_map_tsv}" \
    --taxonomy-edges "${taxonomy_edges}" \
    --model-dir "${model_dir}" \
    --stage1-checkpoint "${stage1_checkpoint}" \
    --threshold 0.5 \
    --candidate-top-m 20 \
    --node-weight-mode unweighted \
    --batch-size 256 \
    --device "${TAXARESP_DEVICE:-auto}" \
    --max-papers "${max_papers}" \
    --progress-every 25 \
    --out-dir "${output_dir}"
  echo "Complete ${mode}: ${label}"
done
