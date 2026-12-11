# 环境、输入与运行

## 可立即验证的范围

`python tools/show_results.py --check` 只依赖标准库，展示并检查已发布汇总的一致性，不冒充逐条预测复算。`python -m unittest discover -s tests -v` 使用合成小样例验证关键不变量，不下载语言模型、不读真实用户历史、不调用模型 API。

安装 `requirements.txt` 可运行核心模块；需要受约束 K-means 初始化/分组时安装 `requirements-tokenizer.txt`。历史 GPU 环境为 Python3.12、torch2.8.0+cu128、transformers5.24.1，精确记录见 [training_environment.json](../provenance/training_environment.json)。公开依赖给出兼容范围，不能将随时间变化的最新安装解释为历史环境的精确锁定。

## 需要自己准备的资产

| 资产 | 约定位置 | 用途 |
|---|---|---|
| train.csv / valid.csv | data/industrial | 列含 user_id、history_item_id、item_id |
| items.json | data/industrial | 字符串商品ID映射至含title的商品对象 |
| 商品内容向量 | data/industrial/Industrial_and_Scientific.emb-qwen-td.npy | 按数值商品ID排序，历史形状[3686,2560] |
| 原始 Qwen 底座 | artifacts/base-model | SFT起点，不能以已训练SFT模型代替 |
| 教师输入表/支持掩码 | artifacts/teacher | teacher_item_input.npy / teacher_input_supported.npy |
| 三组 SID 与 SFT 模型 | artifacts 下对应轮次 | tokenizer、SID和权重必须配套 |
| SFT backup-manifest.json | artifacts/sft-seed42-run1 | 评测/后续RL校验所用的逐文件清单 |

`examples` 是合成格式示意，不能充当正式实验数据。数据来源与预处理可参考上游 MiniOneRec；本仓库不分发原始交互、商品文本、模型权重或私有归档链接。

## 教师与 SID

教师训练函数保留在 `train_teacher.py`；`run_teacher.py` 是本次公开整理新增的可移植驱动，配置中的50轮是示例上限，不是对历史best_teacher轮次的断言。历史汇总仍来自已训练的固定教师；新增驱动没有重跑正式实验。

```bash
python run_teacher.py --config configs/teacher.json --preflight-only
python run_teacher.py --config configs/teacher.json --train
python export_teacher.py --checkpoint artifacts/teacher/best_teacher.pt --train-file data/industrial/train.csv --output-dir artifacts/teacher-export
python initialize_rqvae.py --features data/industrial/Industrial_and_Scientific.emb-qwen-td.npy --output-dir artifacts/rqvae-init
python run_rqvae.py --data-dir data/industrial --teacher-dir artifacts/teacher-export --initial-checkpoint artifacts/rqvae-init/initial_rqvae.pt --output-dir artifacts/rqvae-seed42-run1 --train
python run_export_sid.py --experiment-dir artifacts/rqvae-seed42-run1
```

后三个步骤需要 tokenizer 额外依赖。教师导出、初始化和后续输出拒绝覆盖既有目录；run_rqvae在相同配置/源码指纹下可恢复原实验，换配方必须使用新目录。

## SFT 与完整 valid 评测

`configs/sft` 保存三个条件的配方。示例 SID SHA 对应历史资产；若重新训练了新 SID，必须将对应索引SHA写进配置，不能只换路径。语言模型输出目录、tokenizer及完整backup-manifest需与 `configs/eval` 中的输入对应；本次公开仓库未提供这些私有历史资产，也没有提供从任意新训练产物自动生成完整交付清单的一键工具。

```bash
python run_sft.py --config configs/sft/content_div.json
python run_rec_eval.py --config configs/eval/content_div.json --preflight-only
```

预检不加载语言模型；取消 `--preflight-only` 会加载模型并实际评测。不得在缺少权重、映射和清单时声称已经复现结果。

## RL 配方与停止步数

```bash
python run_rl.py --config configs/rl/aux01.json --preflight-only --verify-weights
python run_rl.py --config configs/rl/aux01.json --train --stop-after-steps 512
python run_rl.py --config configs/rl/aux01.json --train --resume-from outputs/rl-aux01/checkpoint-step000512 --stop-after-steps 1024
```

native、fp32_lr3e6、fp32_lr3e7、aux01分别对应诊断配方。`max_steps=4096` 用来保持历史调度形状；以上短对照的实际更新上限是1024。两次完整4532条valid的自动评测/备份编排属于私有运行工程，不在公开导出中；`run_rl_eval.py`保留为评测库/入口，需提供与该断点匹配的评测配置和训练指纹。

`run_rl.py`使用公开整理后的源码指纹，不冒充原私有冻结runner；精确恢复旧任务需原始源码和checkpoint。公开仓库没有再执行完整GPU训练或旧评测。

## 公开结果的可核对性

聚合指标、对照配置、区间与源审计SHA公开；原始模型、逐条预测与用户历史不公开。因此可以检查汇总自洽和实现逻辑，但不能仅凭这个仓库独立重算完整历史指标。训练种子、时间切分和valid选择偏差等限制见[实验说明](experiments.md)。
