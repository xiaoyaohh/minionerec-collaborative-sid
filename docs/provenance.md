# 来源与公开版本

参考 MiniOneRec：<https://github.com/AkaliKong/MiniOneRec>。本地准备所用参考修订为 `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`。`SASRecModules_ori.py` 复用该项目的基础模块；教师封装和后续实验实现见本仓库。

协同、多样性和残差量化的研究背景为 LETTER：<https://github.com/HonghuiBao2000/LETTER>，论文 <https://arxiv.org/abs/2405.07314>。本项目是有限预算的方法迁移，不是 LETTER 全部架构、教师和训练配置的严格复现。

底座为 Qwen/Qwen2.5-0.5B，修订见 [训练环境记录](../provenance/training_environment.json)。模型和数据遵循各自来源要求，本仓库不重新分发这些资产。

本地原项目已结束实验并归档。公开版本从核心源码导出，RL 统一采用最后一轮冻结的 FP32/辅助项实现，通过配置切换 native、FP32 与辅助权重。公开整理只做运行路径、初始化依赖和入口的适配，没有重新跑正式训练或评测。

公开源文件与原来源的 SHA 见 [source_export.json](../provenance/source_export.json)。移植后的源码哈希不同，不能拿它冒充历史冻结 runner 的逐字节身份。汇总指标记录的是已经完成的历史模型，不是本次发布新跑出的成绩。

教师、RQ-VAE、Sinkhorn和协同损失为本地重实现；SFT/RL工程、评测核验与排障使用AI辅助。本仓库用于方法迁移与受控比较，不声明新算法或严格复现全部上游设置。

公开仓库不包括私人存储目录、SSH 入口/密钥、连接授权、成本记录、模型、用户交互或逐条预测。完整原始审计在私有归档中，本仓库保存其 SHA 与去标识化汇总。许可与上游署名见根目录 LICENSE/NOTICE。
