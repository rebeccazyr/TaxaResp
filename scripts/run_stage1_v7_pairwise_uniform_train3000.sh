#!/usr/bin/env bash
set -euo pipefail

domain="${1:-dblp}"
case "$domain" in
  dblp|uspto) ;;
  *)
    echo "usage: $0 [dblp|uspto]" >&2
    exit 2
    ;;
esac

default_out_dir="outputs/stage1_training/${domain}_grounded_ancestor_owned_"
default_out_dir+="gpt5mini_text_embedding3small_v7_global_b128_train3000_"
default_out_dir+="seed13_pairwise_uniform"

export STAGE1_OBJECTIVE_MODE=pairwise_uniform
export STAGE1_OUT_DIR="${STAGE1_OUT_DIR:-$default_out_dir}"

exec scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh "$domain"
