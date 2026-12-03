# RarestFirst-Struct

`structure_optimize_rarestfirst.py` is a minimal structural extension of the
provided KDD'09 RarestFirst reproduction.

## What remains unchanged

- title-token skills and their historical supports;
- rarest-skill selection;
- collaboration graph, center, shortest paths, and nearest providers;
- the native roster selected by RarestFirst whenever it is structurally
  feasible.

## The only algorithmic change

The original evaluation bridge assigns each task-tree node independently to
the most similar required skill and inherits that skill's provider.  The new
04b stage instead:

1. fixes the RarestFirst provider roster of size `K`;
2. scores every task-tree node against every provider using the same
   character-TF-IDF skill-to-node bridge;
3. searches for `K-1` task-tree cuts, producing `K` connected regions;
4. uses maximum-weight Hungarian matching to assign the regions one-to-one to
   the fixed providers.

Thus every task node is covered exactly once, every responsibility region is
connected, every region has one owner, and owners are injective. No gold test
roster or gold team size is used.

If the RarestFirst provider count exceeds the total number of task-tree nodes,
a bijection is mathematically impossible. The implementation then uses one
region per node and retains the best provider subset; the event is explicitly
recorded. This occurs for 2 of the 500 current DBLP test tasks.

The cut search is beam search; the Hungarian owner assignment is exact for
every visited cut set. Accordingly, describe the method as
`RarestFirst + structure optimization (beam)` rather than exact global
optimization.

## Reproduce the DBLP output

```bash
python3 supplementary/scripts/structure_optimize_rarestfirst.py \
  --source-predictions results/baselines/KDD09-1-predictions.jsonl \
  --role-descriptions-jsonl outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini/stage1_task_node_role_descriptions.jsonl \
  --beam-size 64 \
  --out-dir outputs/rarestfirst_structure_optimized_dblp
```

The output follows the existing TaxaResp-style structured format:

- `native_size_predictions.jsonl`
- `region_assignments.tsv`
- `structured_assignments.jsonl`
- `task_metrics.tsv`
- `summary.json`

Run its unit tests with:

```bash
python3 -m unittest supplementary/tests/test_structure_optimize_rarestfirst.py -v
```
