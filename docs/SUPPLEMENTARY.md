# Supplementary Experiments

The `supplementary/` directory preserves rebuttal and follow-up code for candidate-pool sensitivity, fixed-roster controls, human evaluation, role-grounding audits, teacher scaling, calibration, and structured RarestFirst.

These scripts share the core implementation at the repository root. Their default repository path is derived from the script location, and optional large inputs can be overridden through command-line arguments or environment variables.

Multi-gigabyte candidate-pool histories and embedding unions are not included. The saved main-paper outputs under `results/` remain self-contained for inspection, while the larger supplementary experiments must regenerate or download their inputs.

