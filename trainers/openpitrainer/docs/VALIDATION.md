# 验证说明

本仓库训练入口：单服务器 OpenPI JAX π0.5，58 维绝对关节，trained RTC delay=10，
q01/q99 归一化，loss 按整个 batch 的有效动作元素平均。

2026-11-12 在独立 Python 3.11 环境完成以下离线验证，未使用机器人或占用训练节点 GPU。

| 检查 | 结果 |
|---|---|
| 训练依赖与入口导入 | 通过；OpenPI 路径位于本仓库 `vendor/openpi` |
| 自动化测试 | 12 项通过 |
| 数据准备 | 合并多个 LeRobot v3 数据源，逐值核对 58 维 state/action 顺序、episode/task 重编号 |
| q01/q99 | 与全部输入帧的逐维精确分位数一致，分别统计 state/action；归一化可逆 |
| 视频读取 | 真实 MP4 解码，验证三路 RGB、非零视频偏移和边界帧颜色 |
| 原生数据加载链 | 通过真实 OpenPI transforms/tokenizer/TorchDataLoader；action `[2,50,58]`，三路图像各 `[2,224,224,3]`，尾部 mask 保留 |
| 全尺寸模型计算图 | 3,353,487,146 参数全部可训练，batch=64、horizon=50、action_dim=58；真实前向、反向、优化器更新计算图通过 `jax.eval_shape` |
| 全局 masked loss | 两个 CPU 逻辑设备归约结果正确；不同有效长度时按全 batch 有效帧数加权；padding/RTC prefix 梯度排除 |
| 优化器数值执行 | 小型 58 维网络调用真实上游 `train_step`；loss/梯度有限，全部 58 维投影更新 |
| 保存/续训 | 真实 Orbax 保存及原生恢复参数、Adam、EMA；恢复后下一步与未中断下一步逐值一致 |
| checkpoint 适配文件 | 在独立目录导入；归一化资产与元数据一致，保留 q01q99 和 RTC=10 声明 |
| 静态检查 | Python 语法、Ruff、启动脚本语法通过 |

完整模型检查是**计算图验证**，数值训练使用小型网络；本次没有重新执行 33.53 亿参数
模型的 GPU 全量微调，不据此声称生产 batch 的显存、吞吐或收敛效果已验证。
GPU 镜像中按 README 用自己的数据/base checkpoint 启动即可；显存不足应调整 batch/FSDP。

自动化测试复现：

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  python -m pytest -q
```

完整模型计算图检查（只检查 shape，不加载 base 权重、不执行优化更新）：

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  python scripts/sharpa_pi05/inspect_model.py \
  --dataset /data/prepared/task_ab \
  --output /data/validation/shape \
  --pretrained /data/models/pi05_base
```

`inspect_model.py` 固定 batch=64、FSDP=2；`--compile` 会实际编译此规模计算图，
应仅在有足够资源时额外使用。常规训练入口的 batch/FSDP 可以通过 CLI 设置。
# 本地集成审查（2026-11-17）

修复了断点恢复后数据迭代器从第一轮重新开始的问题。新增确定性的 epoch
shuffle 和按已完成更新定位下一批的机制，回归覆盖轮内恢复、跨轮及 drop-last。
三项数据集集成测试、五项 RTC 合约测试（含两个 CPU 设备的全局 loss 归一化）通过。
真实任务3已通过 batch64 的完整读取/变换：state64×58、action64×50×58、
三路224×224 RGB、有效目标位均正确且数值有限。任务3/4提示语及每轮步数正确。
审查时两个四卡 DLC 任务均在排队；尚未验证完整模型在目标 GPU 上的训练。

