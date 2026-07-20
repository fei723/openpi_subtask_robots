# Sharpa 数据准备工具

本目录存放 Sharpa 专用的离线数据工具，不属于 OpenPI 的训练或推理运行时。训练过程只读取修复完成的数据集；不会导入或执行这里的脚本。

## `repair_sharpa_dataset.py`

这个脚本专门用于已经审计过的 `eco65_sharpa_pick_0717_6d` LeRobot 数据集，并执行以下处理：

- 保留源数据不变，在新目录中生成结果；
- 删除每个 episode 开头的遥操作对齐帧；
- 将 state 和 action 的 Rot6D 从“旋转矩阵前两行”转换成 OpenPI 使用的“前两列”；
- 只保留头部相机、右手相机、32 维 state 和 32 维 action，移除当前任务未使用的触觉字段；
- 把向量列固化为 `float32[32]`，重新生成索引、时间戳、视频和 episode 统计；
- 完整复查 Parquet 类型、数值、旋转矩阵、视频帧数、PTS 以及 LeRobot 加载接口；
- 全部校验通过后才发布输出目录，并写入 `meta/repair_manifest.json`。

脚本包含针对这批数据的 episode 数、帧数和抽样数值门禁，不能当成任意 Sharpa 数据集的通用转换器。换一批原始数据时，应先重新审计并更新门禁，而不是绕过校验。

运行方式：

```bash
uv run examples/sharpa/repair_sharpa_dataset.py \
  --source /path/to/eco65_sharpa_pick_0717_6d \
  --output /path/to/eco65_sharpa_pick_0717_openpi \
  --allow-all-zero-skill
```

`--allow-all-zero-skill` 是显式确认：当前数据的第 32 维 skill 标签全部为 `0`，因此它只能训练基础任务，不能学到原子技能的正触发样本。

脚本拒绝覆盖已经存在的输出目录。若中途失败，源数据不会变化，未完成的结果只会留在输出目录旁边的 `.building-*` 临时目录中。

运行单元测试：

```bash
JAX_PLATFORMS=cpu uv run pytest -q examples/sharpa/repair_sharpa_dataset_test.py
```

## PI0.5 checkpoint 开环验证

`evaluate_open_loop.py` 用于验证基础 PI0.5 或 Sharpa 微调 checkpoint 的离线动作拟合效果。由于当前 checkpoint 不保存训练时的 horizon，调用者必须通过 `--action-horizon H` 明确给出该 checkpoint 实际使用的值，脚本不会从当前源码配置中猜测。评估以 H 帧为一个 chunk：仅在 chunk 起点读一次数据集中的 state、两路图像和 prompt，随后一次性预测 H 步动作，并与 `action[t:t+H]` 比较。episode 尾部由 LeRobot 补齐的 action 会通过 `action_is_pad` 排除，因此每个真实动作帧只计一次。

先用基础 PI0.5 权重做两个 chunk 的接口 smoke test：

```bash
cd /public/hz_nas/suohang/code/openpi-sharpa-single-arm

CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run examples/sharpa/evaluate_open_loop.py \
  --checkpoint-dir /public/hz_nas/suohang/model/openpi-assets/checkpoints/pi05_base \
  --dataset-dir /public/hz_nas/suohang/data/sharpa_pick_0717_fix \
  --action-horizon 50 \
  --episode-indices 0 \
  --max-chunks 2 \
  --max-plot-episodes 0 \
  --output-dir open_loop_eval/pi05_base_smoke
```

smoke test 只验证接口和前两个 chunk，不生成容易误解的残缺 episode 曲线。正式验证不传 `--max-chunks`；不指定 `--episode-indices` 时，脚本默认完整评估前两个 episode，并把它们拼接到同一张时序图。`--checkpoint-dir` 必须指向包含 `params/` 的根目录，不能直接指向 `params/`。基础权重不含 Sharpa 归一化资产，脚本会回退到仓库内的 `assets/pi05_sharpa_single_arm/sharpa_single_arm/norm_stats.json`。

本机 NAS 上的 base 权重和数据可以直接这样验证两个完整 episode：

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run examples/sharpa/evaluate_open_loop.py \
  --checkpoint-dir /mnt/nas/suohang/model/openpi-assets/checkpoints/pi05_base \
  --dataset-dir /mnt/nas/suohang/data/sharpa_pick_0717_fix \
  --action-horizon 50 \
  --output-dir open_loop_eval/pi05_base_nas_ep0_ep1
```

验证一个训练得到的 checkpoint（例如 10000 step）：

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run examples/sharpa/evaluate_open_loop.py \
  --checkpoint-dir /public/hz_oss/suohang/ckpt/pi05_sharpa_single_arm/pi05_sharpa_single_arm_v1/10000 \
  --dataset-dir /public/hz_nas/suohang/data/sharpa_pick_0717_fix \
  --action-horizon 16 \
  --episode-indices 0 1 \
  --output-dir open_loop_eval/pi05_sharpa_10000
```

全量 episode 使用 `--all-episodes`；实际推理次数由 episode 长度和配置中的 `action_horizon` 决定，建议先完成上面的 smoke test。脚本固定每个 `(seed, episode, chunk)` 的 flow noise，因此相同参数下不同 checkpoint 可以公平比较。

每次运行会输出：

- `metrics.json`：整体、分组、逐维、逐 episode，以及 chunk 内第 0～H-1 步的 horizon-wise MSE；
- `predictions.npz`：对齐后的 32D 真值、推理值、帧号、chunk 位置、normalized-local 数值，以及由 Rot6D 重建的 RPY 和逐轴周期误差；
- `open_loop_timeseries.png`：整次验证只生成这一张单列曲线图。默认把两个完整 episode 拼到累计时间轴，曲线在 episode 边界断开，并以粗虚线和 episode 编号标出分界；细灰线表示 chunk 边界。29 行子图严格按 arm `x → y → z → roll → pitch → yaw → q0 … q21 → skill` 纵向排列。XYZ、RPY、手关节、skill 分别使用组内一致的纵轴范围和刻度。

图中的 RPY 会先将 Rot6D 按列约定投影为合法旋转矩阵，再按 `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)` 重建，单位为度。RPY 在每个 episode 内独立展开，预测值对齐到距离 GT 最近的 360° 分支；超过 180° 的欧拉分支切换会断开画线，避免把等价表示切换误画成真实瞬时旋转。图标题中的指标只针对实际画出的 episode 重新计算；如果使用 `--all-episodes` 评估全部数据而只画前两个 episode，不会混用全量指标。

`metrics.json` 中的 `rotation_rpy_wrapped_error_degrees` 会分别给出 roll、pitch、yaw 的周期 MAE/RMSE/max-abs；例如 `179°` 和 `-179°` 的误差按 `2°` 而不是 `358°` 计算。RPY 在 `|pitch|=90°` 附近存在万向节锁，因此它主要用于直观展示，旋转准确度仍应以 `rotation_geodesic_degrees` 为主指标。

`raw_absolute_mse.overall_32d` 混合了米、Rot6D、手关节和 skill 等不同量纲，只适合作为固定数据定义下的 checkpoint 对比。分析训练拟合时应同时查看各分组指标、SO(3) 旋转角误差和 `postprocessed_normalized_local_mse`；后者使用部署端已经完成 Rot6D 投影和 skill clipping 的输出，并不等于训练时未经后处理的 flow-matching loss。另外，如果评估的 episode 已经参与训练，该结果应称为“训练集开环拟合 MSE”，并不代表泛化能力；严格的验证 MSE 需要预先留出的 episode 或独立数据集。

JAX 推理会在所有可见 GPU 上复制模型，因此验证时只暴露一张空闲卡。若 8 张卡都正在训练，应等待训练释放显存或改用另一台有空闲 GPU 的机器，不要让验证进程与训练争抢显存。
