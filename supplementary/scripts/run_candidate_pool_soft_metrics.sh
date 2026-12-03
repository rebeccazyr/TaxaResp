#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kdd_root="${OPENTF_KDD_ROOT:-${repo_root}}"
python_bin="${TAXARESP_PYTHON:-python3}"
result_root="${repo_root}/outputs/candidate_pool_experiment/taxaresp_results"
embedding_dir="${repo_root}/outputs/candidate_pool_experiment/history_embeddings_openai_union"
soft_input_root="${repo_root}/outputs/candidate_pool_experiment/soft_metric_inputs"
tasks_jsonl="${kdd_root}/outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl"
author_history="${soft_input_root}/author_history_papers_union.tsv"
dblp_membership="${soft_input_root}/shared_citegraph_louvain_r1p5/best_membership.tsv"
uspto_membership="${kdd_root}/outputs/citegraph/uspto_test2019_louvain_r1p5/best_membership.tsv"

labels=(
  pre2019_sampled_10k
  gt_coverage_30_10k
  gt_coverage_50_10k
  gt_coverage_70_10k
  gt_covered_matched_10k
)

required=(
  "${kdd_root}/scripts/evaluate_prediction_embed_soft_f1.py"
  "${kdd_root}/scripts/evaluate_prediction_citegraph_soft_f1.py"
  "${tasks_jsonl}"
  "${author_history}"
  "${embedding_dir}/history_paper_embedding_ids.tsv"
  "${embedding_dir}/history_paper_embeddings.npy"
  "${dblp_membership}"
  "${uspto_membership}"
)
for path in "${required[@]}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 2
  fi
done

for label in "${labels[@]}"; do
  prediction_dir="${result_root}/${label}"
  if [[ ! -f "${prediction_dir}/native_size_predictions.jsonl" ]]; then
    echo "Missing full predictions for ${label}: ${prediction_dir}" >&2
    echo "Run scripts/run_taxaresp_candidate_pool_eval.sh --full first." >&2
    exit 2
  fi

  embed_out="${prediction_dir}/embed_soft_f1"
  if [[ -f "${embed_out}/primary_metrics.tsv" ]]; then
    echo "Skip completed Embed-Soft: ${label}"
  else
    if [[ -d "${embed_out}" ]] && find "${embed_out}" -mindepth 1 -print -quit | grep -q .; then
      echo "Refusing to overwrite non-empty incomplete output: ${embed_out}" >&2
      exit 2
    fi
    echo "Start Embed-Soft: ${label}"
    (
      cd "${kdd_root}"
      "${python_bin}" scripts/evaluate_prediction_embed_soft_f1.py \
        --prediction-dir "${prediction_dir}" \
        --out-dir "${embed_out}" \
        --dblp-tasks-jsonl "${tasks_jsonl}" \
        --dblp-author-papers-tsv "${author_history}" \
        --dblp-history-ids-tsv "${embedding_dir}/history_paper_embedding_ids.tsv" \
        --dblp-history-embeddings "${embedding_dir}/history_paper_embeddings.npy"
    )
  fi

  cite_out="${prediction_dir}/citegraph_soft_f1"
  if [[ -f "${cite_out}/primary_metrics.tsv" ]]; then
    echo "Skip completed CiteGraph-Soft: ${label}"
  else
    if [[ -d "${cite_out}" ]] && find "${cite_out}" -mindepth 1 -print -quit | grep -q .; then
      echo "Refusing to overwrite non-empty incomplete output: ${cite_out}" >&2
      exit 2
    fi
    echo "Start CiteGraph-Soft: ${label}"
    (
      cd "${kdd_root}"
      "${python_bin}" scripts/evaluate_prediction_citegraph_soft_f1.py \
        --prediction-dir "${prediction_dir}" \
        --out-dir "${cite_out}" \
        --dblp-tasks-jsonl "${tasks_jsonl}" \
        --dblp-membership "${dblp_membership}" \
        --dblp-resolution 1.5 \
        --uspto-membership "${uspto_membership}" \
        --uspto-resolution 1.5
    )
  fi
done
