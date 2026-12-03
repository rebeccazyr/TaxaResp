#!/usr/bin/env bash
set -euo pipefail

domain="${1:?usage: $0 <dblp|uspto> <no_mil|no_citation_pu>}"
ablation="${2:?usage: $0 <dblp|uspto> <no_mil|no_citation_pu>}"

case "$domain" in
  dblp|uspto) ;;
  *)
    echo "unsupported domain: $domain (expected dblp or uspto)" >&2
    exit 2
    ;;
esac

case "$ablation" in
  no_mil)
    positive_pool_mode="all_members"
    negative_reliability_mode="citation_pu"
    ;;
  no_citation_pu)
    positive_pool_mode="mil"
    negative_reliability_mode="uniform"
    ;;
  *)
    echo \
      "unsupported ablation: $ablation (expected no_mil or no_citation_pu)" \
      >&2
    exit 2
    ;;
esac

default_out_dir="outputs/stage1_training/${domain}_grounded_ancestor_owned_"
default_out_dir+="gpt5mini_text_embedding3small_v7_global_b128_train3000_"
default_out_dir+="seed13_ablation_${ablation}"

export STAGE1_POSITIVE_POOL_MODE="$positive_pool_mode"
export STAGE1_NEGATIVE_RELIABILITY_MODE="$negative_reliability_mode"
export STAGE1_OUT_DIR="${STAGE1_OUT_DIR:-$default_out_dir}"

exec scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh "$domain"
