# Reproduction Guide

## Repository validation

```bash
python3 tools/check_repository.py
python3 -m compileall -q src scripts supplementary/scripts
```

## Unit tests

Install `requirements.txt`, then run the core tests:

```bash
python3 -m pytest tests
python3 -m pytest supplementary/tests
```

Some data-building tests create temporary files only. End-to-end training tests require the external artifacts described in `docs/DATA.md`.

## Recalculate saved evaluations

The repository includes native predictions, structured assignments, and soft-matching summaries. The primary evaluation entry points are:

```bash
python3 scripts/evaluate_prediction_embed_soft_f1.py --help
python3 scripts/evaluate_prediction_citegraph_soft_f1.py --help
python3 scripts/evaluate_structured_quality_assignments.py --help
```

Use `results/dblp/main/` or `results/uspto/main/` as the prediction directory and the packaged baseline assignments under `results/baselines/assignments/`.

## Full pipeline

1. Build and validate the temporal DBLP and USPTO task splits.
2. Generate task-specific role descriptions from the prompts in the paper appendix.
3. Embed role descriptions and time-filtered expert histories.
4. Train Stage-1 with seed 13 and the fixed negative schedule.
5. Select the Stage-1 checkpoint using only the 2018 validation set.
6. Generate assignment-aware teacher boundary labels.
7. Train the hierarchy-aware Stage-2 boundary model.
8. Select one cut threshold using only the 2018 validation set.
9. Freeze all choices and run inference on the 2019 formal test set.
10. Evaluate Exact, Embed-Soft, CiteGraph-Soft, and structured-quality metrics.

The central entry points are `scripts/train_stage1.py`, `scripts/run_selected_stage1_teacher_labels.sh`, `scripts/train_stage2_cut_classifier.py`, `scripts/tune_stage2_v7_cut_threshold.py`, and `scripts/evaluate_stage2_cut_classifier_official.py`.

Role generation and hosted embedding jobs require API credentials. Supply credentials through environment variables; never store them in the repository.

