# TaxaResp

Code, data, and reproduction guide for *Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery*.

[中文说明](README_zh.md) · [Paper PDF](paper/taxaresp.pdf) · [Data](docs/DATA.md) · [Models](docs/MODELS.md) · [Results](docs/RESULTS.md)

TaxaResp predicts more than a flat expert roster. Given a task, a concept taxonomy, and time-filtered expert histories, it:

1. expands the task concepts into a rooted task tree;
2. turns every tree node into a task-specific responsibility role;
3. learns role-expert compatibility from team membership alone;
4. predicts responsibility boundaries in the tree;
5. assigns every connected responsibility region to a distinct expert.

The predicted number of regions is the predicted team size. No test-time roster or team-size oracle is used.

![TaxaResp method overview](paper/figures/method_overview.png)

## Reproduction scope

The repository supports two levels of use.

**Artifact inspection is self-contained.** The repository includes the six 3,000/500/500 task splits, available checkpoints, saved predictions, paper tables, ablations, and all source code and tests. You can validate the release and inspect every reported output without downloading the multi-gigabyte raw corpora.

**End-to-end retraining requires external artifacts.** Raw AMiner DBLP V12 and PatentsView tables, generated role descriptions, text embeddings, citation graphs, and several large history matrices are not stored in Git. Their provenance and expected formats are documented in [docs/DATA.md](docs/DATA.md). The commands below show exactly where each artifact enters the method.

## Paper-to-code map

| Paper step | Purpose | Main implementation | Primary output |
| --- | --- | --- | --- |
| Dataset construction | Create leakage-free 2018 train/validation and 2019 test tasks | `scripts/build_temporal_validation_test_sets.py`, `scripts/build_uspto_role_temporal_splits.py` | task JSONL files |
| Section 4.2, task tree | Expand direct FoS/CPC nodes through the taxonomy and propagate weights | `scripts/generate_stage1_task_node_role_descriptions.py`, `src/stage1_smoke_training.py` | rooted task-local trees |
| Section 4.2, role generation | Generate one grounded role description per task-tree node | `scripts/generate_stage1_task_node_role_descriptions.py` | `stage1_task_node_role_descriptions.jsonl` |
| Equation 2 | Build a node-conditioned profile from an expert's pre-task records | `Stage1SmokeDataset` and `Stage1LossComputer.author_node_vector` | expert vector `z[e,u]` |
| Equations 3-7 | Train MIL positives with citation-aware PU negatives | `Stage1ProjectionModel` and `Stage1LossComputer.compute_batch_loss` | Stage-1 projection checkpoint |
| Section 4.3 retrieval | Retrieve Top-M valid experts for every node | `scripts/select_stage1_projector_on_validation.py` | node rankings and candidate union |
| Equation 8 | Find the best roster-aware tree partition and owner bijection | `scripts/bruteforce_teacher_labels_train.py` or `scripts/generate_dp_teacher_labels_train.py` | edge-cut pseudo-labels |
| Equations 9-12 | Learn boundary probabilities with bidirectional tree sweeps | `HybridTreeCleanCutModel` in `src/stage2_cut_training.py` | Stage-2 boundary checkpoint |
| Equation 13 | Threshold edges and take connected components | `scripts/evaluate_stage2_cut_classifier_official.py` | variable-size responsibility regions |
| Equation 14 | Assign regions injectively with Hungarian matching | `assign_region_owners` in the official evaluator | structured team and ranked roster |
| Section 5.2 | Exact, Embed-Soft, CiteGraph-Soft, and structured evaluation | `scripts/evaluate_*.py` | per-task and aggregate metrics |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Reusable Stage-1, Stage-2, assignment, soft-matching, and USPTO modules |
| `scripts/` | Data preparation, role generation, training, selection, inference, and evaluation entry points |
| `tests/` | Core regression tests |
| `data/` | Canonical DBLP and USPTO task splits and release manifests |
| `models/` | Available validation-selected checkpoints and selection records |
| `results/` | Main predictions, baseline outputs, soft metrics, structured metrics, and ablations |
| `supplementary/` | Sensitivity, auditing, human-evaluation, and additional control scripts |
| `paper/` | Paper PDF, LaTeX chapters, tables, and figures |
| `docs/` | Data, model, result, supplementary, and reproduction notes |

## Environment and release validation

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Validate the packaged release:

```bash
python tools/check_repository.py
shasum -a 256 -c CHECKSUMS.sha256
python -m pytest -q tests
python -m pytest -q supplementary/tests
```

The current release contains 89 passing core tests and 3 passing supplementary tests.

## Data protocol

### Packaged benchmark

| Dataset | Training | Validation | Formal test | Expert pool |
| --- | ---: | ---: | ---: | --- |
| DBLP | 3,000 tasks from 2018 | 500 tasks from 2018 | 500 tasks from 2019 | authors in the corresponding split |
| USPTO | 3,000 tasks from 2018 | 500 tasks from 2018 | 500 tasks from 2019 | inventors in the corresponding split |

The six files are under `data/dblp/` and `data/uspto/`. Each JSONL record contains the task text, year, observed team, direct concepts, and filtering metadata. DBLP stores direct concepts in `fos`; USPTO stores them in `cpc_groups` and mirrors them in `fos` for the shared trainer.

Each retained task has at least three members and at least two direct task nodes. Every member has at least five records before the task year. A 2018 task uses only records and citations from years earlier than 2018; a 2019 task uses only records and citations from years earlier than 2019.

### Rebuilding the temporal splits

DBLP starts from AMiner DBLP V12:

```bash
python scripts/build_temporal_validation_test_sets.py \
  --dblp-json data/raw/dblp.v12.json \
  --out-dir outputs/dblp_temporal_tasks \
  --validation-years 2018 \
  --test-years 2019

python scripts/build_role_training_splits.py \
  --input-jsonl outputs/dblp_filtered_2018_tasks.jsonl \
  --features-tsv outputs/dblp_filter_features.tsv \
  --out-dir outputs/dblp_role_splits \
  --train-size 3000 \
  --test-size 500 \
  --seed 13
```

USPTO starts from PatentsView patent, inventor, CPC, abstract, and citation tables:

```bash
python scripts/build_uspto_role_temporal_splits.py \
  --patent-tsv data/raw/uspt/patent.tsv \
  --inventor-tsv data/raw/uspt/inventor.tsv \
  --cpc-tsv data/raw/uspt/cpc_current.tsv \
  --out-dir outputs/uspto_role_temporal_splits \
  --train-year 2018 \
  --test-year 2019 \
  --train-size 3000 \
  --dev-size 500 \
  --test-size 500 \
  --min-team-size 3 \
  --min-history-patents 5 \
  --min-direct-cpc-groups 2 \
  --seed 13

python scripts/enrich_uspto_patent_abstracts.py \
  --source-dir outputs/uspto_role_temporal_splits \
  --abstract-tsv data/raw/uspt/g_patent_abstract.tsv \
  --out-dir outputs/uspto_role_temporal_splits_with_abstracts

python scripts/validate_uspto_role_temporal_splits.py \
  --dataset-dir outputs/uspto_role_temporal_splits_with_abstracts
```

## Step 1: construct the task tree

For task `P`, the code begins with its direct FoS or CPC nodes. It follows parent links to add connector ancestors, merges overlapping paths, and attaches every retained top-level node to the virtual root `__root__`.

Direct nodes retain their annotated weights. A connector receives the maximum weight among the direct descendants it connects. This implements the task-tree construction in Section 4.2.

The main code paths are:

- `extract_expanded_nodes` and `minimal_connector_paths` for DBLP;
- `extract_expanded_uspto_nodes` for USPTO;
- `MinimalTreeResolver` in `src/stage1_smoke_training.py` when training and inference reconstruct the same topology.

Generate the tree and prompts without calling an LLM:

```bash
python scripts/generate_stage1_task_node_role_descriptions.py \
  --sample-jsonl data/dblp/train_2018_3000.jsonl \
  --out-dir outputs/roles/dblp/train \
  --taxonomy-domain dblp \
  --node-scope expanded \
  --expanded-node-policy minimal_tree \
  --expanded-prompt-variant grounded_ancestor_owned \
  --include-root-role \
  --fos-map data/raw/dblp/FieldsOfStudy.txt \
  --taxonomy-edges data/raw/dblp/13.FieldOfStudyChildren.nt
```

This dry run writes `stage1_task_node_role_prompts.jsonl` and `run_config.json`.

## Step 2: generate and embed task-specific roles

The `grounded_ancestor_owned` prompt used by the paper enforces four important constraints:

- a direct node describes only its task-specific technical facet;
- a connector may aggregate only its listed direct descendants;
- claims must be grounded in title/abstract evidence;
- every output keeps the exact task and node identifiers.

DBLP normally generates all task nodes in one request. USPTO can divide large CPC trees into bounded requests while retaining the remaining patent-local nodes as context.

```bash
export OPENAI_API_KEY=...

python scripts/generate_stage1_task_node_role_descriptions.py \
  --sample-jsonl data/dblp/train_2018_3000.jsonl \
  --out-dir outputs/roles/dblp/train \
  --taxonomy-domain dblp \
  --node-scope expanded \
  --expanded-node-policy minimal_tree \
  --expanded-prompt-variant grounded_ancestor_owned \
  --include-root-role \
  --fos-map data/raw/dblp/FieldsOfStudy.txt \
  --taxonomy-edges data/raw/dblp/13.FieldOfStudyChildren.nt \
  --generate \
  --backend openai \
  --model YOUR_ROLE_MODEL \
  --workers 8
```

The normalized output has one row per `paper_id::node_id` and records the role description, node type, parent IDs, propagated weight, covered direct descendants, and evidence spans.

Embed the role descriptions with the frozen text encoder:

```bash
python scripts/embed_jsonl_texts_openai_parallel.py \
  --input-jsonl outputs/roles/dblp/train/stage1_task_node_role_descriptions.jsonl \
  --ids-out outputs/roles/dblp/train/role_description_embedding_ids.tsv \
  --embeddings-out outputs/roles/dblp/train/role_description_embeddings.npy \
  --id-field id \
  --text-field role_description \
  --model text-embedding-3-small \
  --normalize
```

The paper also evaluates GPT-OSS-20B for role generation and multilingual-e5-large-instruct for embeddings. Downstream code is unchanged as long as role and history vectors use the same encoder and dimension.

## Step 3: build time-filtered node-conditioned expert profiles

Each historical paper or patent is embedded once. The trainer then computes Equation 2 on demand:

1. select only records published before the task year;
2. keep records whose expanded taxonomy reaches node `u`;
3. weight each record by its propagated FoS/CPC weight at `u`;
4. take the weighted mean and L2-normalize it.

The same expert therefore has a different vector at different nodes. For `__root__`, the code uses the normalized mean of all available pre-task records.

The shared Stage-1 loader expects four aligned artifacts:

| File | Meaning |
| --- | --- |
| `author_history_papers.tsv` | expert-to-history-record membership |
| `history_paper_embedding_ids.tsv` | row order of the embedding matrix |
| `history_paper_embeddings.npy` | frozen history text vectors |
| `history_paper_fos_weights.tsv` | history-record-to-taxonomy-node weights |

For DBLP, `scripts/export_history_paper_fos_weights.py` produces the taxonomy weights. For USPTO, `scripts/prepare_uspto_stage1_history_inputs.py` produces inventor membership, CPC node maps, taxonomy edges, and CPC weights.

The central implementation is in `Stage1SmokeDataset`, `load_author_node_history_weights_from_paper_fos`, `author_node_vector`, and `alpha_weighted_expert_embeddings` in `src/stage1_smoke_training.py`.

## Step 4: build citation-aware PU weights

The observed team is positive, but an unobserved expert is not necessarily irrelevant. Citation proximity therefore reduces the loss weight of plausible false negatives.

Build a pre-cutoff expert citation graph:

```bash
python scripts/build_validation_author_citation_graph.py \
  --dblp-json data/raw/dblp.v12.json \
  --validation-jsonl data/dblp/train_2018_3000.jsonl \
  --cutoff-year 2018 \
  --out-dir outputs/citation_graph/dblp_pre2018
```

USPTO uses `scripts/build_uspto_inventor_citation_graph.py` with the corresponding patent-team and citation files.

`CitationProximityWeights.prox` implements Equation 4. `estimate_stage1_citation_threshold.py` estimates the 75th-percentile scale `delta` from positive proximity values. `build_stage1_negative_schedule.py` creates a deterministic seed-13 schedule containing 128 uniformly sampled non-authors per task and epoch, plus their Equation 5 reliability weights.

```bash
python scripts/estimate_stage1_citation_threshold.py \
  --graph-dir outputs/citation_graph/dblp_pre2018 \
  --train-jsonl data/dblp/train_2018_3000.jsonl \
  --quantile 0.75 \
  --out-dir outputs/stage1/dblp/proximity_scale

python scripts/build_stage1_negative_schedule.py \
  --train-jsonl data/dblp/train_2018_3000.jsonl \
  --citation-graph-dir outputs/citation_graph/dblp_pre2018 \
  --out-dir outputs/stage1/dblp/negative_schedule \
  --epochs 10 \
  --sample-size 128 \
  --seed 13 \
  --prox-threshold YOUR_ESTIMATED_DELTA \
  --w-near 0.1 \
  --w-far 1.0 \
  --prox-beta 5 \
  --prox-bias 1
```

## Step 5: train weakly supervised role alignment

Stage 1 receives only the observed author set. It never receives node-owner labels.

For every task node:

- valid observed members form the positive bag;
- `tau_m * logsumexp(scores / tau_m)` implements Equation 3;
- scheduled non-authors form the PU negative bag;
- `negative_weights` implements Equations 4-6;
- `compute_batch_loss` implements Equation 7;
- `identity_regularization_loss` limits distortion of the frozen embedding geometry.

`Stage1ProjectionModel` defines role and expert projections, but the paper configuration freezes the expert projection at identity. Only the 1,536-dimensional role-side map is trained.

```text
projection_dim=1536
init_mode=identity
freeze_expert_proj=true
identity_reg=0.01
tau=0.07
tau_m=0.1
objective_mode=full
# Equivalent runner form: configured + positive_pool_mode=mil
# + negative_reliability_mode=citation_pu
negative_mode=v7
negative_pool_mode=global
global_negative_sample_size=128
lr=3e-5
weight_decay=1e-4
batch_size=8
epochs=10
seed=13
```

The canonical runner supplies the full path set:

```bash
STAGE1_PYTHON=python3 STAGE1_DEVICE=auto \
  scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh dblp

STAGE1_PYTHON=python3 STAGE1_DEVICE=auto \
  scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh uspto
```

Outputs include `config.json`, `train_log.tsv`, `summary.json`, and one checkpoint per epoch under `checkpoints/`.

## Step 6: select Stage 1 and retrieve candidates

`scripts/select_stage1_projector_on_validation.py` evaluates every Stage-1 epoch on the external 2018 validation split. For each epoch, it retrieves per-node Top-M experts for `M in {1,3,5,10,20,50}`.

The selection score is mean micro recall over `M in {1,3,5,10}`, with the earliest epoch winning a tie.

| Dataset | Selected epoch | Packaged checkpoint |
| --- | ---: | --- |
| DBLP | 5 | `models/dblp/stage1/checkpoint_epoch_0005.pt` |
| USPTO | 9 | `models/uspto/stage1/checkpoint_epoch_0009.pt` |

Selection evidence is stored in `selection.json` and `validation_epoch_metrics.tsv`. At inference, the union of the per-node Top-20 lists is passed to the structured stage.

## Step 7: generate assignment-aware teacher cuts

Training rosters identify participants but not their responsibilities. The structured teacher converts each observed roster into edge-cut pseudo-labels.

For a task with `K` observed members, the teacher:

1. considers partitions formed by cutting `K-1` tree edges;
2. scores every region-author pair by Stage-1 compatibility averaged over the full region, so unsupported nodes contribute zero;
3. solves a one-to-one region-author assignment with the Hungarian algorithm;
4. selects the partition with the highest total assignment score;
5. labels its cut edges as 1 and all remaining edges as 0.

This is Equation 8. Two exact solvers are included:

- `scripts/bruteforce_teacher_labels_train.py` enumerates cut sets and is used for small DBLP trees;
- `scripts/generate_dp_teacher_labels_train.py` implements Appendix Algorithm 1 and scales to larger trees.

```bash
TEACHER_PYTHON=python3 TEACHER_DEVICE=cpu \
  scripts/run_selected_stage1_teacher_labels.sh dblp 3000

TEACHER_PYTHON=python3 TEACHER_DEVICE=cpu \
  scripts/run_selected_stage1_teacher_labels.sh uspto 3000
```

The main setting is `region_score_mode=mean_all`. Outputs include `edge_labels.tsv`, `region_assignments.tsv`, `cut_summary.tsv`, `per_paper.jsonl`, and `run_config.json`.

## Step 8: train the hierarchy-aware boundary student

The Stage-2 student predicts whether every parent-child edge is a responsibility boundary.

Each node representation contains the frozen role embedding, `log(1 + node_weight)`, and a one-hot node type: root, direct concept, or connector.

`HybridTreeCleanCutModel` performs two bottom-up and top-down TreeGRU sweeps. For each edge, it constructs local and contextual relations as `[parent, child, abs(parent-child)]`. A learned sigmoid gate adds useful tree context to the local residual branch. This implements Equations 9-11.

`masked_binary_loss` implements the class-balanced binary cross-entropy in Equation 12. Training batches contain whole task trees.

```bash
python scripts/train_stage2_cut_classifier.py \
  --role-descriptions-jsonl outputs/roles/dblp/train/stage1_task_node_role_descriptions.jsonl \
  --role-ids-tsv outputs/roles/dblp/train/role_description_embedding_ids.tsv \
  --role-embeddings outputs/roles/dblp/train/role_description_embeddings.npy \
  --edge-labels-tsv outputs/teacher/dblp/edge_labels.tsv \
  --model-type hybrid_tree_clean \
  --hidden-dim 256 \
  --tree-passes 2 \
  --dropout 0.1 \
  --lr 0.001 \
  --weight-decay 0.0001 \
  --batch-size 128 \
  --epochs 10 \
  --dev-frac 0.15 \
  --seed 13 \
  --threshold 0.5 \
  --out-dir outputs/stage2/dblp
```

The checkpoint with the best internal-development edge F1 at threshold 0.5 is saved as `best_model.pt`. DBLP's packaged model selected epoch 7. The paper reports USPTO epoch 10, but that Stage-2 checkpoint was absent from the source workspace.

## Step 9: choose the global cut threshold

After fixing the Stage-2 checkpoint, `scripts/tune_stage2_v7_cut_threshold.py` evaluates thresholds from 0.05 through 0.95 in increments of 0.01 on the external 2018 validation set.

For each threshold it cuts edges, forms connected components, retrieves the per-node Top-20 union, assigns one expert per region, and computes task-macro variable-size F1. The paper reports `xi=0.70` for both datasets. The selected value and full grid are written under `best_threshold.json` and the accompanying TSV files.

## Step 10: run formal structured inference

`scripts/evaluate_stage2_cut_classifier_official.py` implements Equations 13 and 14. For each 2019 task it:

1. reconstructs the same minimal task tree;
2. predicts a probability for each edge;
3. applies the frozen global threshold;
4. takes connected components as responsibility regions;
5. retrieves Top-20 experts per node and unions the lists;
6. sums node compatibility within each region, assigning zero outside a node's Top-20 list;
7. applies maximum-weight Hungarian matching so one expert cannot own multiple regions;
8. ranks assigned experts by their region scores.

The number of connected regions is the native predicted team size.

| Output | Contents |
| --- | --- |
| `edge_predictions.tsv` | boundary probability and binary cut for every edge |
| `raw_region_assignments.tsv` | one row per predicted connected component |
| `region_assignments.tsv` | final expert-owned responsibilities |
| `expert_ranking.tsv` | roster ranked by assigned-region score |
| `native_size_predictions.jsonl` | portable roster predictions |
| `per_task_metrics.tsv` | exact metrics for every task |
| `metrics_summary.tsv` | aggregate exact and team-size metrics |
| `run_config.json` | checkpoint, threshold, paths, and decoder settings |

The paper's main decoder uses independent fixed-threshold cuts followed by Hungarian assignment. The optional `--assignment-aware` mode in `src/stage2_assignment_aware.py` is an experimental reranker, not the main decoder.

## Step 11: evaluate the predictions

### Exact and team-size metrics

The official inference script calculates fixed-`K` precision, recall, and F1 for `K={2,5,10}`, native-size Exact F1, and team-size MAE.

### Embed-Soft F1

`scripts/evaluate_prediction_embed_soft_f1.py` constructs a pre-task mean history embedding for each expert and applies maximum one-to-one matching. Validation-selected cosine-distance thresholds are 0.3065 for DBLP and 0.2989 for USPTO.

### CiteGraph-Soft F1

`scripts/evaluate_prediction_citegraph_soft_f1.py` treats experts in the same pre-task Louvain citation community as soft matches. The frozen resolution is 1.5 for both datasets.

### Structured-team quality

`scripts/evaluate_structured_quality_assignments.py` calculates:

- Functional Coverage: whether the roster contains expertise for the task nodes;
- Owner Fitness: whether the assigned owner is suitable for each node;
- Expertise Diversity: Jensen-Shannon separation of member expertise profiles;
- Responsibility Connectivity: whether each active expert owns a connected subgraph;
- Load Imbalance: normalized variation in assigned task weight.

Saved paper outputs are mapped in [docs/RESULTS.md](docs/RESULTS.md).

## Ablations and backbone variants

| Paper variant | Code switch or runner | Saved output |
| --- | --- | --- |
| Global expert profile | `--expert-profile-mode global` | `results/ablations/representation/global_profile/` |
| Unaligned role-profile cosine | `--score-space raw_cosine` | `results/ablations/representation/raw_cosine/` |
| Pairwise-uniform objective | `--objective-mode pairwise_uniform` and `scripts/run_dblp_pairwise_uniform_end_to_end.sh` | `results/ablations/stage2/` |
| Local teacher | `scripts/run_stage2_responsibility_ablations.sh` | `results/ablations/stage2/.../local_teacher/` |
| Local edge predictor | `--model-type edge_mlp_clean` | `results/ablations/stage2/.../local_edge/` |
| Independent owner selection | `--owner-decoder independent` | `results/ablations/stage2/.../independent_owner/` |
| GPT-5-mini vs GPT-OSS-20B | `--model` in role generation | `results/ablations/backbone_sensitivity/` |
| TE3S vs multilingual E5 | embedding model and aligned matrix paths | `results/ablations/backbone_sensitivity/` |

## Packaged checkpoints and reproducibility notes

| Dataset | Stage 1 | Stage 2 | Saved formal outputs |
| --- | --- | --- | --- |
| DBLP | epoch 5 included | epoch 7 included | included |
| USPTO | epoch 9 included | paper reports epoch 10; checkpoint missing | predictions, assignments, configuration, and metrics included |

One provenance distinction must be preserved. Appendix B and the packaged DBLP selection artifacts identify Stage-1 epoch 5 and a validation-selected cut threshold of 0.70. The frozen `results/dblp/main/run_config.json` records an earlier Stage-1 epoch-3/threshold-0.50 run whose metrics match the packaged paper table row. The repository keeps that file unchanged as run provenance. A strict fresh reproduction should execute the validation-selected pipeline above and compare its output separately.

The USPTO Stage-2 checkpoint was not present in the source workspace. `results/uspto/main/` contains all 500 formal predictions and evaluation files, but fresh USPTO inference requires restoring or retraining `best_model.pt`.

## Citation and license

Use [CITATION.cff](CITATION.cff), or cite:

> Yirui Zhang, Yixuan Tang, Hang Feng, and Anthony Kum Hoe Tung. Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery. 2027.

No software license has been selected for this release. Choose and add a license before making the repository public; see [LICENSE_STATUS.md](LICENSE_STATUS.md).
