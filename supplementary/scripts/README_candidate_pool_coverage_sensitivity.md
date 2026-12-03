# Candidate-coverage sensitivity experiment

This experiment separates candidate recall from performance after candidate
construction.  Every pool has exactly 10,000 authors.

- `P` is the existing label-independent pre-2019 stratified sample.
- `G` is the existing matched-size pool containing all 1,898 unique historical
  test members.
- `G-30%`, `G-50%`, and `G-70%` start from `G` and retain the nearest integer
  number of unique test members at the requested coverage.

The intermediate pools use only authors from `P ∪ G`.  When a test member is
removed from `G`, the script restores the exact `P \ G` distractor that the
original `G` construction removed for that member.  Each pair has the same
pre-2019 history-count stratum.  The 33 test members shared by `P` and `G` are
always retained because they have no `P \ G` counterpart.  A single seeded
retention order makes the retained GT sets nested across 30%, 50%, and 70%.

## Build and audit the pools

```bash
python3 scripts/build_candidate_pool_coverage_sensitivity.py
```

The main audit files are:

- `outputs/candidate_pool_experiment/coverage_sensitivity/manifest.json`
- `outputs/candidate_pool_experiment/coverage_sensitivity/construction_summary.tsv`
- `outputs/candidate_pool_experiment/coverage_sensitivity/member_plan.tsv`
- `outputs/candidate_pool_experiment/gt_coverage_{30,50,70}_10k/candidate_pool.tsv`
- `outputs/candidate_pool_experiment/gt_coverage_{30,50,70}_10k/task_gt_coverage.tsv`

The builder also writes filtered author-history inputs for each pool and one
shared `P ∪ G` paper-to-FoS table.  Existing union embeddings are sufficient;
no new embedding API calls are needed.

## Preflight and full evaluation

```bash
bash scripts/run_taxaresp_candidate_pool_eval.sh --preflight
bash scripts/run_taxaresp_candidate_pool_eval.sh --full
bash scripts/run_candidate_pool_soft_metrics.sh
python3 scripts/summarize_taxaresp_candidate_pool_results.py
```

The exact evaluator skips already-completed `P` and `G` results.  The soft
metric runner similarly skips completed outputs, so the commands add only the
three controlled-coverage conditions on an existing checkout.

## Camera-ready description

Starting from the fully covered pool $G$, we retain nested 30%, 50%, and 70%
subsets of the unique historical test members.  For each removed member, we
restore the history-stratum-matched distractor from the label-independent pool
$P$ that was displaced when constructing $G$, keeping the candidate pool fixed
at 10,000.  This label-informed diagnostic isolates how Exact and Soft F1 vary
with candidate coverage, while $P$ remains the label-independent evaluation
condition.
