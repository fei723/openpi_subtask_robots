# Sharpa PI0.5

## 训练与归一化统计

默认配置使用正式 train100 数据：

- 数据：`/public/hz_oss/suohang/data/eco65_sharpa_skillv1_0722_0724_6d_lowres_train100`
- 模型：PI0.5，32D action，action horizon 50
- 训练：8 卡 FSDP、batch size 32、16 workers、60000 steps
- checkpoint：每 10000 step 保存并保留
- W&B：online

服务器和本地共用双向同步的工程；服务器代码目录是
`/public/hz_oss/suohang/code/openpi-sharpa-single-arm`，本地对应
`/mnt/nas/suohang/code/openpi-sharpa-single-arm`。只有虚拟环境、
基础权重缓存、训练中的 checkpoint 和 W&B 临时文件放在服务器本地
`${HOME}/.local/share/openpi-venvs/openpi-sharpa-single-arm`、
`/root/openpi_cache`、`/root/ckpt` 和 `/root/wandb`。旧 NAS 挂载目录
已经废弃，不能再用于训练。

归一化统计只使用 state 和 action。正式脚本默认以 32×32 零图像占位，
不解码视频；需要排查视频链路时才显式增加 `--decode-videos`：

```bash
cd /public/hz_oss/suohang/code/openpi-sharpa-single-arm

bash training_sh/compute_sharpa_norm_stats.sh

# 临时覆盖数据集，或显式启用视频解码
bash training_sh/compute_sharpa_norm_stats.sh \
  --repo-id /path/to/lerobot_dataset \
  --decode-videos
```

统计文件会写到
`/public/hz_oss/suohang/code/openpi-sharpa-single-arm/assets/pi05_sharpa_single_arm_train100/sharpa_single_arm_train100/norm_stats.json`；
本地双向同步路径是
`/mnt/nas/suohang/code/openpi-sharpa-single-arm/assets/pi05_sharpa_single_arm_train100/sharpa_single_arm_train100/norm_stats.json`。
train100 必须使用这个独立 asset ID，不能复用旧数据对应的
`sharpa_single_arm/norm_stats.json`。启动脚本会计算 SHA256，并拒绝已确认
不匹配 train100 的旧统计文件。

首次训练前，把基础权重从 OSS 持久化目录复制到本机缓存：

```bash
mkdir -p /root/openpi_cache/openpi-assets/checkpoints/pi05_base
cp -rL --no-preserve=ownership,mode \
  /public/hz_oss/suohang/model/openpi-assets/checkpoints/pi05_base/. \
  /root/openpi_cache/openpi-assets/checkpoints/pi05_base/
```

服务器默认以 resume 模式启动
`pi05_sharpa_skill_mask_train100_normv2` 实验：

```bash
cd /public/hz_oss/suohang/code/openpi-sharpa-single-arm
bash training_sh/setup_sharpa_env.sh

nohup bash training_sh/start_sharpa_pi05.sh \
  > /root/pi05_sharpa_skill_mask_train100_normv2.log 2>&1 &
```

脚本从自身位置推导仓库目录，不再硬编码代码路径。训练完成后先从
`/root/ckpt` 直接复制到 `/public/hz_oss/suohang/ckpt`，再逐文件回读并
校验 SHA256；只有校验通过才写入 `.openpi-sync-complete`。数据路径、
实验名、训练步数、worker 数等均可通过脚本顶部列出的环境变量覆盖。

### Skill action loss mask 对照实验

Sharpa 配置默认开启逐时间步、逐维度的 skill loss mask。对 action horizon
中的每个 GT action 独立判断 skill：当归一化后的目标 skill 大于 0
（原始标签为 1）时，仅屏蔽原子技能接管的 22D 手关节
`action[9:31]`；9D EE `action[0:9]` 和 skill `action[31]` 始终参与
flow-matching loss。mask 后按未屏蔽维度数重新取均值，因此每个 timestep
与无 mask 训练保持可比权重。

启动 mask 实验（默认）：

```bash
SHARPA_SKILL_ACTION_LOSS_MASK=1 \
SHARPA_EXP_NAME=pi05_sharpa_skill_mask_train100_normv2 \
bash training_sh/start_sharpa_pi05.sh fresh
```

启动无 mask 对照实验：

```bash
SHARPA_SKILL_ACTION_LOSS_MASK=0 \
SHARPA_EXP_NAME=pi05_sharpa_no_skill_mask_train100_normv2 \
bash training_sh/start_sharpa_pi05.sh fresh
```

两个实验必须使用不同的 `SHARPA_EXP_NAME`，并保持数据集、初始化权重、
随机种子、batch size、训练步数和其他超参数完全一致。也可以绕过启动脚本，
分别向 `scripts/train.py` 传入 `--model.skill-action-loss-mask` 或
`--model.no-skill-action-loss-mask`。

## PI0.5 真机 Client

真机侧只有两个生产文件：

- `real_client.py`：连接通用 OpenPI WebSocket Server，校验 32D 协议，组装观测、解析动作块并按指定频率调度；
- `hardware.py`：ECO65 机械臂、Sharpa 22D 手和两路相机的唯一硬件边界。

`hardware.py` 当前故意只保留接口，`create_hardware()` 会抛出 `NotImplementedError`。需要在这个文件中实现同步读取观测、下发绝对 EE/手关节目标、reset、hold、急停和资源释放。机械臂若只接受关节目标，IK 也属于该硬件实现。坐标系、单位、关节顺序、安全限位和 watchdog 必须复用数据采集与现有运控栈的定义，不能由 Client 猜测。

硬件实现的验收边界是：构造和只读观测不能使能运动；`read_observation()` 必须返回同一时刻语义下的 `xyz + R_base_ee + 22D hand + 两路 RGB`；`command_targets()` 接收绝对目标并在下发前执行工作空间、关节、速度和碰撞限制；watchdog 必须运行在不依赖 Python、网络和推理 Server 的底层；相机 SDK 如果输出 BGR，必须在硬件层转换为 HWC RGB `uint8`。当前 LeRobot 元数据没有记录手关节单位，接入前必须从采集代码和控制器代码共同确认，不能只根据字段名假定为弧度。

下位机不需要安装 JAX、训练代码或模型权重。可以建立独立的轻量环境，只安装通用 Client 和现场硬件依赖：

```bash
python3.11 -m venv .venv-sharpa-client
source .venv-sharpa-client/bin/activate
python -m pip install -e packages/openpi-client
# 再安装 hardware.py 实现所需的 ECO65 / Sharpa / 相机 SDK。
```

GPU 机器继续使用通用 Server，不需要新增 Sharpa Server：

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_sharpa_single_arm \
  --policy.dir /path/to/pi05_sharpa_single_arm/59999
```

硬件接口实现后，先在下位机做只读推理测试。没有 `--enable-motion` 时，Client 会读取真机观测并调用 Server，但不会下发动作：

```bash
python examples/sharpa/real_client.py \
  --host <GPU_SERVER_IP> \
  --port 8000 \
  --inference-timeout-seconds 120 \
  --execute-steps 1 \
  --max-steps 10
```

`--prompt` 不传时默认使用训练数据中的任务文本
`Pick up the orange, rotate it until the label is visible, then place it on the fruit tray.`；
只有执行其他任务时才需要显式覆盖。

确认 observation、Server 返回值和硬件安全层后，才显式允许运动：

```bash
python examples/sharpa/real_client.py \
  --host <GPU_SERVER_IP> \
  --port 8000 \
  --inference-timeout-seconds 5 \
  --execute-steps 1 \
  --max-steps 10 \
  --enable-motion
```

`--execute-steps` 表示每次从 Server 返回的 action chunk 中实际执行多少步。Client 不根据当前源码猜测 checkpoint horizon，而是检查该值不超过本次响应的真实 `H`。当前数据集采集频率为 30 Hz，因此 chunk 内动作调度的 `--control-hz` 默认 30；这不会改变模型的 action horizon。同步 Client 会在两个 chunk 之间等待采集观测和 Server 推理，因此跨 chunk 的命令间隔还会包含推理延迟，并不保证全程无缝 30 Hz。底层控制必须持续保持/插值最后一个有效目标，并具备独立于 Python、网络和 Server 的短周期 watchdog。若后续实测要求连续无间隙控制，应在明确观测时序后增加异步推理与动作双缓冲，不能仅调大 `--execute-steps` 来掩盖延迟。

`--inference-timeout-seconds` 必须显式指定；一次推理超过该值会进入异常路径并调用硬件急停。这个应用层超时不能替代底层 watchdog。首次 JAX 推理可能包含编译时间，开始真机运动前应先用只读模式完成 Server 预热，并根据实测推理延迟确定该值。`--reset-on-start` 可能移动机器人，所以只有同时传入 `--enable-motion` 才允许使用。收到 `SIGTERM` 或 `Ctrl-C` 时，Client 会走 hold 和资源释放流程。

Server 返回的每个动作都是统一的 32D 绝对目标：`xyz(3) + Rot6D(6) + hand(22) + skill(1)`。Client 会先校验所选 action block 的全部 32D 动作，再将 Rot6D 投影回旋转矩阵，只把前 31 维交给 `hardware.py`。当前 Client 尚未接入原子技能执行器，因此观测端暂时固定 `skill=0`，预测端 skill 只做 `[0, 1]` 范围校验，不会直接触发硬件行为。接入原子技能时必须升级并显式校验协议，而不是加入隐藏阈值。

不连接真机的 Client 回归测试：

```bash
uv run pytest -q examples/sharpa/real_client_test.py
```

## PI0.5 checkpoint 开环验证

`evaluate_open_loop.py` 用于验证基础 PI0.5 或 Sharpa 微调 checkpoint 的离线动作拟合效果。由于当前 checkpoint 不保存训练时的 horizon，调用者必须通过 `--action-horizon H` 明确给出该 checkpoint 实际使用的值，脚本不会从当前源码配置中猜测。评估以 H 帧为一个 chunk：仅在 chunk 起点读一次数据集中的 state、两路图像和 prompt，随后一次性预测 H 步动作，并与 `action[t:t+H]` 比较。episode 尾部由 LeRobot 补齐的 action 会通过 `action_is_pad` 排除，因此每个真实动作帧只计一次。

先用基础 PI0.5 权重做两个 chunk 的接口 smoke test：

```bash
cd /public/hz_oss/suohang/code/openpi-sharpa-single-arm

CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run examples/sharpa/evaluate_open_loop.py \
  --config-name pi05_sharpa_single_arm_train100 \
  --checkpoint-dir /root/openpi_cache/openpi-assets/checkpoints/pi05_base \
  --dataset-dir /public/hz_oss/suohang/data/eco65_sharpa_skillv1_0722_0724_6d_lowres_train100 \
  --action-horizon 50 \
  --episode-indices 0 \
  --max-chunks 2 \
  --max-plot-episodes 0 \
  --output-dir open_loop_eval/pi05_base_smoke
```

smoke test 只验证接口和前两个 chunk，不生成容易误解的残缺 episode 曲线。正式验证不传 `--max-chunks`；不指定 `--episode-indices` 时，脚本默认完整评估前两个 episode，并把它们拼接到同一张时序图。`--checkpoint-dir` 必须指向包含 `params/` 的根目录，不能直接指向 `params/`。基础权重不含 Sharpa 归一化资产，train100 配置会回退到共享工程的 `assets/pi05_sharpa_single_arm_train100/sharpa_single_arm_train100/norm_stats.json`。

不传 `--output-dir` 时，评估结果自动写入
`open_loop_eval/YYYYMMDD_HHMMSS_<experiment>_<step>/`；同一秒内重复启动会追加
`_02`、`_03`，不会覆盖已有结果。只有需要固定目录名时才显式传
`--output-dir`。

另一台机器验证时，`--dataset-dir` 必须指向包含完整 Parquet 和视频文件的
lowres 数据集副本：

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run examples/sharpa/evaluate_open_loop.py \
  --config-name pi05_sharpa_single_arm_train100 \
  --checkpoint-dir /mnt/nas/suohang/model/openpi-assets/checkpoints/pi05_base \
  --dataset-dir /mnt/nas/suohang/data/eco65_sharpa_skillv1_0722_0724_6d_lowres_train100 \
  --action-horizon 50 \
  --output-dir open_loop_eval/pi05_base_nas_ep0_ep1
```

验证一个训练得到的 checkpoint（例如 10000 step）：

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run examples/sharpa/evaluate_open_loop.py \
  --config-name pi05_sharpa_single_arm_train100 \
  --checkpoint-dir /public/hz_oss/suohang/ckpt/pi05_sharpa_single_arm_train100/pi05_sharpa_skill_mask_train100_normv2/59999 \
  --dataset-dir /public/hz_oss/suohang/data/eco65_sharpa_skillv1_0722_0724_6d_lowres_train100 \
  --action-horizon 50 \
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

### 导出开环评估交付包

`export_open_loop_bundle.py` 可以把开环脚本、推理所需的 `params + assets`、
前若干个完整 LeRobot episode 和可选参考结果整理到同一目录。它不会包含约
31 GB 的 `train_state`，因此交付包可用于推理和评估，但不能恢复优化器续训。

```bash
python examples/sharpa/export_open_loop_bundle.py \
  --checkpoint-dir /path/to/experiment/59999 \
  --dataset-dir /path/to/lerobot_dataset \
  --output-dir /path/to/open_loop_release \
  --num-episodes 2 \
  --reference-results-dir /path/to/open_loop_eval_result
```

同一文件系统内临时整理时可以增加 `--hardlink-checkpoint`，避免额外占用一份
权重空间；把交付目录复制到其他位置时仍会得到正常的完整文件。导出程序会生成
`README.md`、相对路径启动脚本、内容清单和 `SHA256SUMS`。接收方应先运行
`sha256sum -c SHA256SUMS`，再按交付包 README 指定的 Git revision 执行评估。
