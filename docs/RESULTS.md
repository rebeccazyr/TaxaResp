# Paper Results Map

## Main results

| Paper content | Repository path |
| --- | --- |
| DBLP TaxaResp prediction and metrics | `results/dblp/main/` |
| USPTO TaxaResp prediction and metrics | `results/uspto/main/` |
| DBLP structured-quality summary | `results/dblp/structured_quality/` |
| USPTO structured-quality summary | `results/uspto/structured_quality/` |
| RarestFirst, vBnn, TNTRec, and PTF predictions | `results/baselines/` |
| Embed-Soft evaluation | `results/soft_matching/embed/` |
| CiteGraph-Soft evaluation | `results/soft_matching/citegraph/` |

## Ablations

| Study | Repository path |
| --- | --- |
| Backbone sensitivity | `results/ablations/backbone_sensitivity/` |
| Representation ablations | `results/ablations/representation/` |
| Responsibility and Stage-2 ablations | `results/ablations/stage2/` |

The paper-ready LaTeX tables are under `paper/tables/`. Saved per-task outputs are retained so aggregate values can be audited rather than relying only on the formatted tables.

## Reported formal settings

- DBLP: Stage-1 epoch 5, Stage-2 epoch 7, cut threshold 0.70, Top-20 candidates.
- USPTO: Stage-1 epoch 9, Stage-2 epoch 10, cut threshold 0.70, Top-20 candidates.
- Both domains use validation-frozen soft-matching parameters and 2019 formal test tasks.

