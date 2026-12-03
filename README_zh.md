# TaxaResp 代码与数据说明

这是论文《Who Does What? Structured Team Formation via Weakly-Supervised Responsibility Discovery》的 GitHub 发布目录。仓库已经合并核心实现、补充实验、测试、论文 PDF、正式数据切分、现有模型、基线预测和主要结果。

## 已包含内容

- `src/` 和 `scripts/`：TaxaResp 的完整核心代码与运行入口。
- `tests/`：核心回归测试。
- `data/`：DBLP 与 USPTO 的 3,000 个训练、500 个验证、500 个正式测试任务。
- `models/`：DBLP Stage-1、DBLP Stage-2 和 USPTO Stage-1 checkpoint。
- `results/`：论文主结果、结构质量、soft matching、基线预测与消融结果。
- `supplementary/`：候选池敏感性、人工评测、审稿控制实验和案例分析脚本。
- `paper/`：13 页论文 PDF、章节、表格和图。

## 未直接放入 GitHub 的内容

AMiner DBLP V12 原始文件约 12GB，PatentsView 原始表约 9.2GB，角色与历史嵌入矩阵为多 GB 文件。这些内容不适合进入普通 Git 仓库，下载来源和预期路径记录在 [docs/DATA.md](docs/DATA.md)。

USPTO Stage-2 正式模型 checkpoint 在原工作区中缺失，因此仓库保留了完整正式预测、配置和指标，但暂时不能重新执行 USPTO 推理。详见 [docs/MODELS.md](docs/MODELS.md)。

## 上传前操作

```bash
python3 tools/check_repository.py
git init -b main
git add .
git commit -m "Initial TaxaResp artifact release"
```

公开仓库前需要由代码所有者选择许可证；当前没有擅自添加开源许可证。

