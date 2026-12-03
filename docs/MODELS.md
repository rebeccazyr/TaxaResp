# Packaged Model Checkpoints

## Included checkpoints

| Dataset | Stage | Selection | Path |
| --- | --- | --- | --- |
| DBLP | Stage-1 role alignment | Validation-selected epoch 5 | `models/dblp/stage1/checkpoint_epoch_0005.pt` |
| DBLP | Stage-2 boundary model | Seed 13, best epoch 7 | `models/dblp/stage2/best_model.pt` |
| USPTO | Stage-1 role alignment | Corrected validation-selected epoch 9 | `models/uspto/stage1/checkpoint_epoch_0009.pt` |

Run configurations, selection records, and epoch metrics are stored beside the checkpoints.

## Missing USPTO Stage-2 checkpoint

The formal USPTO Stage-2 checkpoint was absent from the local source workspace. The model used seed 13, best epoch 10, hidden size 256, two tree sweeps, dropout 0.1, AdamW learning rate 0.001, weight decay 0.0001, and whole-tree batch size 128. Formal inference used Stage-1 epoch 9, cut threshold 0.70, per-node Top-20 retrieval, `max_weighted` history aggregation, and Hungarian unique-owner assignment.

The saved output under `results/uspto/main/` contains all 500 task predictions, assignments, configuration, and metrics. Restoring the original `best_model.pt` is required only for fresh inference or full retraining validation.

## Binary storage

All included checkpoint files are below GitHub's 100MiB hard file limit. They may still be moved to Git LFS or a GitHub Release if long-term repository history size is a concern.

