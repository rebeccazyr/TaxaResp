# TaxaResp

TaxaResp is the reference artifact for *Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery*. It predicts both team membership and an explicit division of labor: connected responsibility regions in a task taxonomy, each assigned to a distinct expert.

This repository contains the complete implementation, tests, paper PDF, the six canonical DBLP and USPTO task splits, three available validation-selected checkpoints, baseline predictions, main results, and ablation outputs. Multi-gigabyte raw datasets and embedding matrices are documented but intentionally excluded from Git.

## Repository contents

| Path | Contents |
| --- | --- |
| `src/` | Reusable Stage-1, Stage-2, soft-matching, and USPTO modules |
| `scripts/` | Dataset preparation, training, selection, inference, and evaluation entry points |
| `tests/` | Core regression tests |
| `data/` | Canonical 3,000/500/500 DBLP and USPTO task splits plus source manifests |
| `models/` | Available validation-selected Stage-1 and Stage-2 checkpoints |
| `results/` | Main predictions, baseline predictions, structured metrics, and ablations |
| `supplementary/` | Rebuttal, sensitivity, auditing, and human-evaluation scripts |
| `paper/` | The 13-page paper PDF, section sources, tables, and figures |
| `docs/` | Data, reproduction, model, result, and release notes |

## Main benchmark

| Dataset | Train | Validation | Test | Task year |
| --- | ---: | ---: | ---: | --- |
| DBLP | 3,000 | 500 | 500 | 2018 / 2018 / 2019 |
| USPTO | 3,000 | 500 | 500 | 2018 / 2018 / 2019 |

Each retained task has at least three members and two direct task concepts. Every member has at least five records before the task year. Histories and citation signals are strictly time-filtered.

## Quick start

Create an environment and inspect the packaged artifact:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/check_repository.py
python -m pytest tests/test_citation_proximity.py \
  tests/test_embed_soft_f1.py \
  tests/test_citegraph_soft_f1.py \
  tests/test_stage2_assignment_aware.py
```

The packaged task splits and predictions are sufficient for inspecting the benchmark and saved results. Full training additionally requires the external raw datasets, generated role descriptions, and large embedding matrices listed in [docs/DATA.md](docs/DATA.md).

## Reproduction paths

- Recalculate saved metrics: [docs/REPRODUCE.md](docs/REPRODUCE.md)
- Locate paper tables and outputs: [docs/RESULTS.md](docs/RESULTS.md)
- Understand checkpoint coverage: [docs/MODELS.md](docs/MODELS.md)
- Review data provenance and exclusions: [docs/DATA.md](docs/DATA.md)
- Read the Chinese guide: [README_zh.md](README_zh.md)

## Important release note

The USPTO Stage-2 formal checkpoint is not present in the source workspace. Its frozen-threshold predictions, run configuration, and metrics are included under `results/uspto/main/`, so the reported result can be inspected and re-evaluated, but fresh USPTO inference requires restoring that checkpoint.

No software license has been selected for this artifact. See [LICENSE_STATUS.md](LICENSE_STATUS.md) before making the repository public.

## Citation

Use [CITATION.cff](CITATION.cff), or cite the paper:

> Yirui Zhang, Yixuan Tang, Hang Feng, and Anthony Kum Hoe Tung. Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery. 2027.

