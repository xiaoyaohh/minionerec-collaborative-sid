# MiniOneRec 协同 SID 与训练诊断

围绕一个问题完成的生成式推荐项目：**把交互协同信号注入商品 SID，是否能改善后续推荐？**

项目实现了 SASRec 教师 → RQ-VAE 商品编码 → 四 token SID → 多任务 SFT → 合法商品约束生成，并进一步比较 RL 的参数精度、学习率和 SFT 辅助损失。研究与实验已结束，公开仓库提供核心实现、汇总指标和可核对的实验说明。

**结论：当前实验没有证明协同 SID 或后续 RL 稳定优于内容基线。** 项目的主要产出是完整实现、真实/打乱协同对照、数值问题诊断以及对负结果的解释。

## 项目概览

```mermaid
flowchart LR
    H[训练交互] --> T[SASRec 教师]
    C[商品内容向量] --> Q[RQ-VAE]
    T -->|固定教师协同约束| Q
    Q --> S[三层学习码 + 消歧 token]
    S --> F[多任务 SFT]
    F --> G[合法 SID 约束生成]
    F --> R[组内相对优势 RL]
    R --> G
    G --> E[完整 valid 评测与独立复算]
```

- [实验设计与完整结果](docs/experiments.md)：对照关系、主终点、区间与结论限制。
- [实现细节](docs/design.md)：张量形状、梯度路径、合法生成和 FP32 主权重。
- [环境、输入与运行](docs/reproduce.md)：快速检查、训练入口和复现限制。
- [来源与公开版本说明](docs/provenance.md)：上游、代码复用和 AI 辅助范围。

## 主要结果

Industrial_and_Scientific，3686 件商品，完整 valid 为 4532 条历史；以下为 seed42、三轮 SFT 后的同协议比较。R@10 与 N@10 均为比例。

| SID 条件 | Recall@10 | NDCG@10 |
|---|---:|---:|
| 内容 + 多样性 | **0.159532** | **0.119794** |
| 内容 + 真实协同 + 多样性 | 0.156002 | 0.117040 |
| 内容 + 打乱协同 + 多样性 | 0.158429 | 0.119500 |

真实协同减内容的 Recall@10 差为 −0.003530；用户聚类配对 bootstrap 95% 区间为 [−0.010331, 0.003320]，包含零。区间针对已训练模型，不覆盖训练种子或方案选择的不确定性。

后续 RL 从**真实协同组 SFT**起步；这些方案不能取代上表的内容 SFT 作为最强 valid 参照。

| 1024 次更新终点 | Recall@10 | NDCG@10 |
|---|---:|---:|
| 真实协同 SFT，未做 RL | 0.156002 | 0.117040 |
| 原 native BF16 RL，lr=3e-6 | 0.157767 | 0.117582 |
| FP32 主权重，lr=3e-6 | 0.150927 | 0.113660 |
| FP32 主权重，lr=3e-7，无辅助项 | 0.156664 | 0.117600 |
| FP32 主权重，lr=3e-7，SFT 辅助项 0.1 | 0.155560 | 0.116948 |

降低学习率修复了高学习率退化；辅助监督在本次权重和预算下没有达到预期。658/1024 条无辅助项训练历史的候选全未命中，这推动了密集监督对照的设计。

机器可读指标见 [results/validation.json](results/validation.json)。早期两个种子的 test 原型单独记录在 [results/early_prototype.json](results/early_prototype.json)，**不作为后来 SFT/RL 模型的 test 结果**。

## 代码导航

| 环节 | 主要文件 | 关注点 |
|---|---|---|
| SASRec 教师 | [teacher_model.py](teacher_model.py)、[teacher_data.py](teacher_data.py)、[train_teacher.py](train_teacher.py) | 历史截断、padding 掩码、最后有效位置、输入商品向量 |
| 协同 SID | [rqvae_model.py](rqvae_model.py)、[train_rqvae.py](train_rqvae.py) | 残差量化、Sinkhorn、对比对齐、固定打乱教师 |
| 商品映射 | [export_sid.py](export_sid.py)、[run_export_sid.py](run_export_sid.py) | 最近邻导出、碰撞消歧、完整目录覆盖 |
| SFT | [sft_data.py](sft_data.py)、[run_sft.py](run_sft.py) | 多任务样本、仅回答监督、tokenizer/嵌入一致性 |
| 生成与评测 | [sid_constraints.py](sid_constraints.py)、[generate_rec.py](generate_rec.py)、[rec_metrics.py](rec_metrics.py) | 合法前缀树、去重、全部历史进入分母 |
| RL 诊断 | [run_rl.py](run_rl.py)、[rl_master_optimizer.py](rl_master_optimizer.py)、[rl_sft_aux.py](rl_sft_aux.py) | FP32 累计更新、固定参考、真实目标辅助分支 |

这里的 RL 使用组内标准化优势和参考约束，**没有 PPO clipping**。不将其描述为完整 PPO 或官方 GRPO 库的逐项复现。

## 快速查看与验证

不下载模型、数据，也不调用模型 API：

```bash
python tools/show_results.py --check
```

安装核心依赖后运行小规模 CPU 单元检查：

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/check_release.py
```

码本初始化与训练分组额外需要 `requirements-tokenizer.txt`。完整模型、原始交互和逐条预测不随公开仓库发布；历史大文件已私下归档。这里没有承诺第三方仅克隆仓库就能复算全部历史逐条预测，也没有重新验收干净机器上的从零训练。

## 贡献与边界

这是学习和受控工程实验，覆盖教师模型、离散编码、监督微调和RL诊断。SFT/RL工程、评测与排障有AI辅助；复用模块及上游方法见来源说明。

CSV 缺少时间戳，严格全局时间泄漏控制未独立核实。后续比较主要为单种子，且方案在观察 valid 后提出；没有在这批模型上重新评测 test，不声称显著或跨种子稳定提升。

方法背景：[MiniOneRec](https://github.com/AkaliKong/MiniOneRec)、[LETTER](https://github.com/HonghuiBao2000/LETTER)。代码来源与许可见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。
