# TaxaResp 论文方法与代码复现指南

这是论文《Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery》的代码、数据与复现说明。

[English README](README.md) · [论文 PDF](paper/taxaresp.pdf) · [数据说明](docs/DATA.md) · [模型说明](docs/MODELS.md) · [结果索引](docs/RESULTS.md)

TaxaResp 不只预测一个扁平的专家名单。它根据任务文本、概念分类体系和时间过滤后的专家历史，依次完成：

1. 把任务直接概念扩展为一棵任务树；
2. 为每个树节点生成任务特定的责任角色；
3. 只用团队成员名单学习“角色—专家”匹配；
4. 预测任务树中的责任边界；
5. 把每个连通责任区域分配给不同专家。

预测出的连通区域数量就是模型预测的团队规模，测试时不使用真实团队人数或真实成员名单。

![TaxaResp 方法总览](paper/figures/method_overview.png)

## 仓库可以复现到什么程度

本仓库支持两种使用方式。

**仓库内可以直接完成发布物核查。** 六个正式任务切分、现有 checkpoint、论文预测结果、基线、消融实验、论文表格、源代码和测试都已包含，可以直接检查文件、指标和实现。

**从原始数据重新训练需要外部大文件。** AMiner DBLP V12、PatentsView 原始表、LLM 生成的角色描述、大型文本嵌入矩阵、引用图和历史特征矩阵没有放入普通 Git 仓库。下载来源、文件格式和预期位置见 [docs/DATA.md](docs/DATA.md)。下面按照论文顺序说明这些外部文件在代码的哪一步进入。

## 论文步骤与代码入口

| 论文步骤 | 作用 | 主要代码 | 主要产物 |
| --- | --- | --- | --- |
| 数据集构建 | 生成无时间泄漏的 2018 训练/验证与 2019 测试任务 | `scripts/build_temporal_validation_test_sets.py`、`scripts/build_uspto_role_temporal_splits.py` | 任务 JSONL |
| 第 4.2 节：任务树 | 沿 FoS/CPC 分类体系补齐祖先节点并传播权重 | `scripts/generate_stage1_task_node_role_descriptions.py`、`src/stage1_smoke_training.py` | 每个任务的局部树 |
| 第 4.2 节：角色生成 | 为任务树的每个节点生成任务特定的角色描述 | `scripts/generate_stage1_task_node_role_descriptions.py` | `stage1_task_node_role_descriptions.jsonl` |
| 公式 2 | 用任务发生前的历史记录构建节点条件专家画像 | `Stage1SmokeDataset`、`Stage1LossComputer.author_node_vector` | 专家向量 `z[e,u]` |
| 公式 3-7 | 用 MIL 正样本和引用感知 PU 负样本训练对齐层 | `Stage1ProjectionModel`、`Stage1LossComputer.compute_batch_loss` | Stage-1 checkpoint |
| 第 4.3 节：候选检索 | 为每个节点检索 Top-M 有效专家并取并集 | `scripts/select_stage1_projector_on_validation.py` | 节点排序与候选池 |
| 公式 8 | 联合优化树切分和真实成员的一一分配 | `scripts/bruteforce_teacher_labels_train.py` 或 `scripts/generate_dp_teacher_labels_train.py` | 边界伪标签 |
| 公式 9-12 | 通过双向树传播学习边界概率 | `src/stage2_cut_training.py` 中的 `HybridTreeCleanCutModel` | Stage-2 checkpoint |
| 公式 13 | 按阈值切边并求连通分量 | `scripts/evaluate_stage2_cut_classifier_official.py` | 可变数量的责任区域 |
| 公式 14 | 用匈牙利算法把不同区域分给不同专家 | 正式推理脚本中的 `assign_region_owners` | 结构化团队与专家排序 |
| 第 5.2 节 | 计算 Exact、Embed-Soft、CiteGraph-Soft 和结构指标 | `scripts/evaluate_*.py` | 单任务与汇总指标 |

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `src/` | Stage-1、Stage-2、分配、soft matching 和 USPTO 公共模块 |
| `scripts/` | 数据准备、角色生成、训练、模型选择、推理和评测入口 |
| `tests/` | 核心回归测试 |
| `data/` | DBLP 与 USPTO 正式任务切分及发布清单 |
| `models/` | 当前存在的验证集选择 checkpoint 与选择记录 |
| `results/` | 主结果、基线、soft matching、结构指标和消融结果 |
| `supplementary/` | 敏感性实验、审计、人工评测和补充控制实验 |
| `paper/` | 论文 PDF、LaTeX 章节、表格和图片 |
| `docs/` | 数据、模型、结果和复现补充说明 |

## 环境与仓库校验

建议使用 Python 3.10 或更高版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

验证当前发布目录：

```bash
python tools/check_repository.py
shasum -a 256 -c CHECKSUMS.sha256
python -m pytest -q tests
python -m pytest -q supplementary/tests
```

当前版本包含 89 个核心测试和 3 个补充测试。

## 数据切分与时间约束

| 数据集 | 训练集 | 验证集 | 正式测试集 | 专家池 |
| --- | ---: | ---: | ---: | --- |
| DBLP | 2018 年 3,000 个任务 | 2018 年 500 个任务 | 2019 年 500 个任务 | 对应切分中的作者 |
| USPTO | 2018 年 3,000 个任务 | 2018 年 500 个任务 | 2019 年 500 个任务 | 对应切分中的发明人 |

六个 JSONL 文件位于 `data/dblp/` 和 `data/uspto/`。每条记录包含任务文本、年份、真实团队、直接概念和过滤信息。DBLP 的直接概念保存在 `fos`；USPTO 使用 `cpc_groups`，同时为了复用训练代码也映射到 `fos`。

每个任务至少有 3 名成员和 2 个直接任务节点，每名成员在任务年份之前至少有 5 条历史记录。2018 年任务只能使用 2018 年以前的记录与引用；2019 年测试任务只能使用 2019 年以前的信息。

从原始 DBLP 文件生成时间任务：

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

从 PatentsView 表生成 USPTO 数据：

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

## 第一步：构建任务树

程序先读取任务的直接 FoS 或 CPC 节点，再沿父节点向上补齐连接祖先。重复路径会合并，最上层保留节点会连接到虚拟根节点 `__root__`。

直接节点保留原始标注权重；连接节点继承其直接后代中的最大权重。这对应论文第 4.2 节。

关键实现：

- DBLP：`extract_expanded_nodes`、`minimal_connector_paths`；
- USPTO：`extract_expanded_uspto_nodes`；
- 训练与推理重建树：`src/stage1_smoke_training.py` 中的 `MinimalTreeResolver`。

只生成任务树和提示词，不调用 LLM：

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

这个 dry run 会写出 `stage1_task_node_role_prompts.jsonl` 和 `run_config.json`。

## 第二步：生成并编码任务特定角色

论文使用的 `grounded_ancestor_owned` 提示词要求：

- 直接节点只描述自己负责的技术侧面；
- 连接祖先只能聚合其列出的直接后代；
- 任务事实必须有标题或摘要中的原文证据；
- 输出必须保留原始 `paper_id` 和 `node_id`。

DBLP 通常一次生成一个任务的全部节点。USPTO 的 CPC 节点较多时，程序会分批请求，同时把同一专利的其他节点作为上下文。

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

标准化结果中，每条记录对应一个 `paper_id::node_id`，包含角色文本、节点类型、父节点、传播权重、覆盖的直接后代和证据片段。

随后用冻结编码器生成角色向量：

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

论文还测试了 GPT-OSS-20B 和 multilingual-e5-large-instruct。只要角色向量与历史记录向量使用相同编码器和维度，后续代码无需修改。

## 第三步：构建节点条件专家画像

历史论文或专利只编码一次。训练器在运行时实现公式 2：

1. 只保留任务年份之前的记录；
2. 只保留其分类扩展能够到达节点 `u` 的记录；
3. 使用该记录在节点 `u` 上传播得到的 FoS/CPC 权重；
4. 加权求均值并做 L2 归一化。

因此，同一个专家在不同节点会得到不同画像。虚拟根节点使用该专家全部可用历史的归一化均值。

Stage-1 数据加载器需要四个对齐文件：

| 文件 | 含义 |
| --- | --- |
| `author_history_papers.tsv` | 专家与历史记录的对应关系 |
| `history_paper_embedding_ids.tsv` | 嵌入矩阵行顺序 |
| `history_paper_embeddings.npy` | 冻结的历史文本向量 |
| `history_paper_fos_weights.tsv` | 历史记录在分类节点上的权重 |

DBLP 使用 `scripts/export_history_paper_fos_weights.py` 输出分类权重；USPTO 使用 `scripts/prepare_uspto_stage1_history_inputs.py` 输出发明人历史、CPC 节点表、分类边和 CPC 权重。

核心实现在 `src/stage1_smoke_training.py` 的 `Stage1SmokeDataset`、`load_author_node_history_weights_from_paper_fos`、`author_node_vector` 和 `alpha_weighted_expert_embeddings`。

## 第四步：构建引用感知的 PU 权重

真实团队成员是正样本，但没有出现在团队中的专家不一定无关。论文通过引用接近度降低潜在假负样本的损失权重。

```bash
python scripts/build_validation_author_citation_graph.py \
  --dblp-json data/raw/dblp.v12.json \
  --validation-jsonl data/dblp/train_2018_3000.jsonl \
  --cutoff-year 2018 \
  --out-dir outputs/citation_graph/dblp_pre2018
```

USPTO 对应入口是 `scripts/build_uspto_inventor_citation_graph.py`。

`CitationProximityWeights.prox` 实现公式 4；`estimate_stage1_citation_threshold.py` 估计第 75 百分位尺度 `delta`；`build_stage1_negative_schedule.py` 按 seed 13 为每个任务、每个 epoch 固定抽取 128 个非作者，并写入公式 5 的可靠性权重。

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

## 第五步：训练弱监督角色对齐

Stage-1 只看到团队成员集合，不使用节点负责人标注。

对每个任务节点：

- 有效真实成员组成正样本包；
- `tau_m * logsumexp(scores / tau_m)` 实现公式 3；
- 固定抽取的非作者组成 PU 负样本包；
- `negative_weights` 实现公式 4-6；
- `compute_batch_loss` 实现公式 7；
- `identity_regularization_loss` 限制投影不要破坏预训练嵌入空间。

`Stage1ProjectionModel` 在代码中包含角色侧与专家侧投影，但论文主配置把专家侧固定为单位映射，只训练 1,536 维角色侧线性层。

```text
projection_dim=1536
init_mode=identity
freeze_expert_proj=true
identity_reg=0.01
tau=0.07
tau_m=0.1
objective_mode=full
# 标准脚本中的等价写法：configured + positive_pool_mode=mil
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

标准脚本已经写好 DBLP 与 USPTO 的完整参数：

```bash
STAGE1_PYTHON=python3 STAGE1_DEVICE=auto \
  scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh dblp

STAGE1_PYTHON=python3 STAGE1_DEVICE=auto \
  scripts/run_stage1_v7_grounded_ancestor_owned_train3000.sh uspto
```

输出包括 `config.json`、`train_log.tsv`、`summary.json` 和 `checkpoints/` 下每个 epoch 的模型。

## 第六步：选择 Stage-1 并生成候选池

`scripts/select_stage1_projector_on_validation.py` 在独立的 2018 验证集上评估每个 epoch，并对 `M={1,3,5,10,20,50}` 计算节点 Top-M 检索。

选择指标是 `M={1,3,5,10}` 上的平均 micro recall；并列时选择更早 epoch。

| 数据集 | Stage-1 epoch | 仓库 checkpoint |
| --- | ---: | --- |
| DBLP | 5 | `models/dblp/stage1/checkpoint_epoch_0005.pt` |
| USPTO | 9 | `models/uspto/stage1/checkpoint_epoch_0009.pt` |

对应 `selection.json` 和 `validation_epoch_metrics.tsv` 与模型放在同一目录。正式推理时，各节点 Top-20 列表的并集成为 Stage-2 候选池。

## 第七步：用 assignment-aware teacher 生成边界伪标签

训练集只提供真实成员，不提供责任边界。对于有 `K` 名成员的任务，teacher 会：

1. 考察切断 `K-1` 条边得到的可行分区；
2. 用 Stage-1 分数评估“区域—真实成员”匹配，分母使用完整区域大小；
3. 用匈牙利算法求区域与成员的一一分配；
4. 选择总分最高的树分区；
5. 把切断边标为 1，其余边标为 0。

这对应公式 8。仓库包含两个精确求解器：

- `scripts/bruteforce_teacher_labels_train.py`：枚举 cut set，适合较小 DBLP 树；
- `scripts/generate_dp_teacher_labels_train.py`：实现附录 Algorithm 1 的 owner-labelled tree DP。

```bash
TEACHER_PYTHON=python3 TEACHER_DEVICE=cpu \
  scripts/run_selected_stage1_teacher_labels.sh dblp 3000

TEACHER_PYTHON=python3 TEACHER_DEVICE=cpu \
  scripts/run_selected_stage1_teacher_labels.sh uspto 3000
```

论文主配置使用 `region_score_mode=mean_all`。输出包括 `edge_labels.tsv`、`region_assignments.tsv`、`cut_summary.tsv`、`per_paper.jsonl` 和 `run_config.json`。

## 第八步：训练层次边界 student

Stage-2 对每条父子边预测它是不是责任边界。节点输入包含冻结角色向量、`log(1 + node_weight)`，以及 root/direct/connector 三类 one-hot。

`HybridTreeCleanCutModel` 进行两轮自底向上和自顶向下的 TreeGRU。每条边分别构建局部关系和上下文关系 `[parent, child, abs(parent-child)]`，再用 sigmoid gate 把有用上下文加入局部残差，对应公式 9-11。

`masked_binary_loss` 实现公式 12 的类别平衡 BCE；batch 单位是完整任务树。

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

内部开发集上以 0.5 计算 edge F1，最优模型保存为 `best_model.pt`。DBLP 仓库模型选择 epoch 7；论文记录 USPTO epoch 10，但原工作区没有对应 checkpoint。

## 第九步：在验证集选择全局 cut threshold

Stage-2 checkpoint 固定后，`scripts/tune_stage2_v7_cut_threshold.py` 在独立 2018 验证集上扫描 0.05 到 0.95，步长 0.01。

每个阈值都会切边、求连通分量、合并节点 Top-20 候选、执行一一分配，并计算 task-macro variable-size F1。论文记录两个数据集都选择 `xi=0.70`，结果写入 `best_threshold.json` 和对应 TSV。

## 第十步：运行正式结构化推理

`scripts/evaluate_stage2_cut_classifier_official.py` 实现公式 13 和 14。对每个 2019 任务，程序：

1. 重建同样的 minimal task tree；
2. 预测每条边的边界概率；
3. 使用验证集冻结阈值切边；
4. 把连通分量作为责任区域；
5. 为每个节点检索 Top-20 专家并取并集；
6. 在区域内累加节点匹配分数，Top-20 之外记 0；
7. 通过最大权重匈牙利匹配保证不同区域由不同专家负责；
8. 按区域得分对专家排序。

连通区域数量就是 native predicted team size。

| 文件 | 内容 |
| --- | --- |
| `edge_predictions.tsv` | 每条边的概率和 cut/keep 结果 |
| `raw_region_assignments.tsv` | 每个预测连通分量 |
| `region_assignments.tsv` | 最终专家责任区域 |
| `expert_ranking.tsv` | 按区域得分排序的专家名单 |
| `native_size_predictions.jsonl` | 可移植的团队预测 |
| `per_task_metrics.tsv` | 每个任务的 Exact 指标 |
| `metrics_summary.tsv` | 汇总指标和团队规模误差 |
| `run_config.json` | checkpoint、阈值、路径和 decoder 配置 |

论文主方法使用“固定阈值独立切边，再做匈牙利分配”。`src/stage2_assignment_aware.py` 中的 `--assignment-aware` 是额外实验，不是论文主 decoder。

## 第十一步：评测

### Exact 与团队规模

正式推理脚本计算 `K={2,5,10}` 的 precision、recall、F1，以及 native-size Exact F1 和团队规模 MAE。

### Embed-Soft F1

`scripts/evaluate_prediction_embed_soft_f1.py` 用任务发生前的历史向量计算专家均值表示，再做最大一一匹配。验证集冻结的 cosine-distance 阈值为 DBLP 0.3065、USPTO 0.2989。

### CiteGraph-Soft F1

`scripts/evaluate_prediction_citegraph_soft_f1.py` 把同一历史引用图 Louvain 社区中的专家视为 soft match，两个数据集的 resolution 都是 1.5。

### 结构化团队质量

`scripts/evaluate_structured_quality_assignments.py` 计算：

- Functional Coverage：团队是否包含覆盖任务节点的专业能力；
- Owner Fitness：实际负责人是否适合对应节点；
- Expertise Diversity：成员能力分布的 Jensen-Shannon 差异；
- Responsibility Connectivity：每个活跃成员的责任是否形成连通子图；
- Load Imbalance：责任权重在成员间是否失衡。

论文表格与保存结果的对应位置见 [docs/RESULTS.md](docs/RESULTS.md)。

## 消融实验与 backbone

| 论文变体 | 代码开关或入口 | 保存结果 |
| --- | --- | --- |
| Global expert profile | `--expert-profile-mode global` | `results/ablations/representation/global_profile/` |
| Unaligned role-profile cosine | `--score-space raw_cosine` | `results/ablations/representation/raw_cosine/` |
| Pairwise-uniform objective | `--objective-mode pairwise_uniform`、`scripts/run_dblp_pairwise_uniform_end_to_end.sh` | `results/ablations/stage2/` |
| Local teacher | `scripts/run_stage2_responsibility_ablations.sh` | `results/ablations/stage2/.../local_teacher/` |
| Local edge predictor | `--model-type edge_mlp_clean` | `results/ablations/stage2/.../local_edge/` |
| Independent owner selection | `--owner-decoder independent` | `results/ablations/stage2/.../independent_owner/` |
| GPT-5-mini / GPT-OSS-20B | 角色生成的 `--model` | `results/ablations/backbone_sensitivity/` |
| TE3S / multilingual E5 | 嵌入模型和矩阵路径 | `results/ablations/backbone_sensitivity/` |

## 当前 checkpoint 与复现注意事项

| 数据集 | Stage-1 | Stage-2 | 正式预测 |
| --- | --- | --- | --- |
| DBLP | epoch 5 已包含 | epoch 7 已包含 | 已包含 |
| USPTO | epoch 9 已包含 | 论文记录 epoch 10，但 checkpoint 缺失 | 预测、责任分配、配置和指标已包含 |

需要保留一个来源差异：论文附录 B 和 `models/dblp/stage1/selection.json` 指向 DBLP Stage-1 epoch 5，附录记录验证阈值为 0.70；但冻结的 `results/dblp/main/run_config.json` 记录的是更早的 epoch-3、阈值 0.50 运行，其指标与仓库中的论文表格行一致。仓库没有修改这个历史配置文件，以免伪造运行来源。严格复现应按上面的验证集选择流程重新运行，并把新输出单独保存后比较。

USPTO Stage-2 的 `best_model.pt` 不在原始工作区中。`results/uspto/main/` 已包含 500 个正式测试任务的预测和评测文件，但重新执行 USPTO 推理需要恢复或重新训练该 checkpoint。

## 引用与许可证

可使用 [CITATION.cff](CITATION.cff)，或引用：

> Yirui Zhang, Yixuan Tang, Hang Feng, and Anthony Kum Hoe Tung. Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery. 2027.

当前发布目录尚未选择软件许可证。公开 GitHub 仓库前请确定许可证并添加 `LICENSE`，说明见 [LICENSE_STATUS.md](LICENSE_STATUS.md)。
