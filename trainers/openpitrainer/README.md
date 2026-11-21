> 本分支集成说明见 [INTEGRATION.md](INTEGRATION.md)。默认训练 10 个实际 epoch，每 0.2 个 epoch 保存一次。

# OpenpiTrainer

独立的 OpenPI JAX π0.5 监督训练仓库。输入已有的 Tianji 双臂 + Sharpa 双手
LeRobot v3.0 数据，完成数值缓存、全量微调、trained RTC、保存及续训。
只支持单服务器，可使用单卡或多卡；不含机器人连接、部署服务、工作流、RL、数据清洗。

## 在现有训练镜像中启动

使用已经配置好依赖的训练镜像，进入镜像的 OpenPI Python 环境：

```bash
git clone https://github.com/YiPan-ECLab/OpenpiTrainer.git
cd OpenpiTrainer
bash scripts/setup_image.sh
```

安装脚本只把本仓库自带的 OpenPI 和 openpi-client 绑定到当前 Python 环境，
不重新安装 CUDA/JAX。必须使用随库版本，因为它包含 trained RTC 和训练适配依赖。
若当前解释器名不是 `python`，设置 `PYTHON=/path/to/python`。
核心版本为 Python 3.11、JAX 0.5.3、Flax 0.10.2、Orbax 0.11.13、Torch 2.7.1；
Torch 仅用于数据加载与视频解码，模型训练使用 JAX。详细依赖见上游 `uv.lock`。
视频默认使用镜像中的 torchcodec，亦可设置 `OPENPI_VIDEO_BACKEND=pyav`。

## 数据要求

数据根目录包含 `meta/info.json`、`meta/tasks.parquet`、
`meta/episodes/chunk-*/file-*.parquet`、`data/chunk-*/file-*.parquet` 和视频。
当前入口读取 LeRobot **v3.0**，不是任意机器人数据的自动适配器。

State 与 action 都是 **58 维绝对关节角，单位 rad**，顺序固定：

| 字段后缀 | 维数 | 拼接位置 |
|---|---:|---|
| `left_arm_joint_pos` | 7 | 0–6 |
| `left_hand_joint_pos` | 22 | 7–28 |
| `right_arm_joint_pos` | 7 | 29–35 |
| `right_hand_joint_pos` | 22 | 36–57 |

字段前缀分别为 `observation.state.` 和 `action.`。
三路图像字段是 `observation.images.head_color`、
`observation.images.left_wrist_color`、`observation.images.right_wrist_color`。
任务语言来自 `meta/tasks.parquet`；三路 RGB 使用 episode 内的视频偏移与时间戳对齐。
数据本身须已经符合绝对关节语义，程序不会把相对动作或位姿转换成绝对关节。

## 最短训练流程

下列 `/data/...` 替换为节点上的实际路径。`pi05_base` 是含 `params/` 的原始
32 维 OpenPI π0.5 base checkpoint；准备数据只读原数据，输出目录必须不存在。

```bash
python scripts/sharpa_pi05/prepare.py \
  --sources /data/lerobot/task_a /data/lerobot/task_b \
  --output /data/prepared/task_ab

python scripts/sharpa_pi05/validate_data.py /data/prepared/task_ab --decode

# 使用一张卡时设为 0，并把 --fsdp-devices 改为 1。
export CUDA_VISIBLE_DEVICES=0,1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
set -o pipefail
python -u scripts/sharpa_pi05/train.py \
  --dataset /data/prepared/task_ab \
  --pretrained /data/models/pi05_base \
  --output /data/models/task_ab_run1 \
  --batch-size 64 --fsdp-devices 2 --workers 4 \
  --steps 30000 --save-freq 10000 --log-freq 10 \
  2>&1 | tee train.log
```

全局 batch 必须整除可见 GPU 数量，FSDP 数必须整除 GPU 数。显存不足时先减小 batch；
全量微调 π0.5 的显存需求明显高于推理。首次初始化/编译比稳态训练慢。
首次分词可能下载 PaliGemma tokenizer，可通过 `OPENPI_DATA_HOME` 指定已有缓存。

续训：使用相同数据、base 路径和模型配置、同一 output，添加 `--resume`。
`--steps` 表示目标总步数，而非追加步数。目录中的数字是实际优化器更新次数。
续训恢复参数、Adam 状态和 EMA；数据打乱迭代器从头创建，因此不是逐样本严格复现中断点。

## 训练配置与数据流程

1. 逐字段校验 shape、有限值、帧序号、episode 边界、视频路径；拼接成 58 维
   `state.npy` 和 `actions.npy`，保留任务、时间戳和视频偏移。可合并多个同配置数据集。
2. 对所有输入数据每一维分别统计 q01/q99/min/max/mean/std。训练默认 **q01/q99**：
   `(x - q01) / (q99 - q01 + 1e-6) * 2 - 1`。
   q01/q99 是全部输入帧的真实 1%/99% 分位数，采用线性插值，不平均各源分位数，
   不把 chunk 重叠或尾部补齐帧重复计入统计。State 与 action 独立统计。
   保留上游行为：超出分位区间的值可以超出 [-1,1]，不裁剪。
3. 每帧取未来 50 步 action；episode 尾部不足时重复最后一帧，并通过 mask 排除 padding loss。
   图片按原视频时间取帧，进入上游缩放、增广；离散 state 与任务文本共同分词，最多 512 tokens。
4. 全量微调 PaliGemma 2B + Gemma 300M 动作专家；只对 base 的动作输入/输出投影
   从 32 扩到 58 维，新增投影参数零初始化。其余权重严格匹配。
5. trained RTC 在训练时随机选 0–10 步 clean prefix，作用于**全部 58 维**。
   prefix 和 padding 不参与 loss；loss 为全 batch 有效目标元素的 flow-matching MSE。
6. BF16 计算、激活重算、EMA 0.99。AdamW：β=(0.9,0.95)、ε=1e-8、
   weight_decay=1e-10、梯度范数裁剪 1；学习率 warmup 1000 步、峰值 2.5e-5，
   cosine 到第 30000 步降至 2.5e-6。改变总训练步数不会自动改变此 schedule。
   模型/loss 在 `model.py`，优化配置在 `config.py` 及上游 `training/optimizer.py`。

日志输出 JSON 行，包括 `step`、`loss`、`grad_norm`、`param_norm`、平均每步时间和 ETA。
数据缓存保存原视频的绝对路径，训练期间必须保持源视频可访问。

## Task 3 右腕框监督

在同一份 DemoCrop 数据上联合训练 PI05 RTC 动作和目标框。坐标按 PaliGemma 的
`ymin, xmin, ymax, xmax` 顺序量化成 1,024 档，分别预测枪体的喷嘴和架上的目标枪头。
训练代码为两个框分别加上 `Locate the pipette nozzle.` 与
`Locate the target pipette tip still in the rack.`，动作分支继续接收数据集的任务指令。
动作专家通过原来的 RTC 路径计算 loss。框标签只提供给负责预测该框的 VLM token。
动作推理仍使用现有服务入口和 checkpoint 格式。

标注 JSON 与已准备数据的源数据集名匹配。每条记录使用该 LeRobot 数据集的
`episode_index` 和从 0 开始的 `frame_index`。坐标是**存盘右腕裁剪图**里的
`[xmin, ymin, xmax, ymax]` 像素边界，`image_size` 是 `[宽, 高]`。
透明枪头装上后，`target_tip_in_rack` 留空。框不可见或没有标注时写 `null` 或省略该对象，
该帧仍参与动作训练。以下数字仅作格式示例。

```json
{
  "version": 2,
  "dataset_id": "t03_attach_pipette_tip-demo-crop500-leftpad",
  "camera": "right_wrist_color",
  "image_size": [500, 500],
  "coordinate_space": "crop_xyxy_pixels",
  "annotations": [
    {"episode_index": 0, "frame_index": 12, "pipette_nozzle": [80, 40, 107, 77], "target_tip_in_rack": null}
  ]
}
```

```bash
python scripts/sharpa_pi05/bbox.py --dataset "$PREPARED_DATA" --annotations "$BBOX_JSON"

python -u scripts/sharpa_pi05/train.py \
  --dataset "$PREPARED_DATA" --pretrained "$PI05_BASE" --output "$RUN_DIR" \
  --bbox-annotations "$BBOX_JSON" --bbox-loss-weight 0.1 \
  --batch-size 64 --fsdp-devices 4 --epochs 10
```

验证脚本输出有效训练帧的标注覆盖数和 SHA-256。DLC 计划传入 `bbox_annotations`、
`bbox_annotation_sha256` 和 `bbox_loss_weight`。训练和续训核对标注快照。
训练日志分别记录 `loss_action`、`bbox_ce`、`bbox_token_accuracy` 和 `bbox_boxes`。
总 loss 为 `loss_action + 0.1 × bbox_ce`，CE 按全局批次的有效坐标 token 平均。
同数据跑动作对照可设置 `--bbox-loss-weight 0`。

使用共享内存暂存权重时，按节点可用内存配置 `--checkpoint-min-free-gib` 和
`--checkpoint-ram-wait-seconds`。有 `--archive` 时可加 `--no-keep-local-checkpoint`，
归档完成后释放本机的中间 checkpoint。训练计划也支持对应的 `checkpoint_min_free_gib`、
`checkpoint_ram_wait_seconds` 和 `keep_local_checkpoint` 字段。

## Task 4 右腕框监督

Task 4 使用原始三路 RGB。框标在全幅右腕图，按模型实际使用的等比缩放和填充变换坐标。
11 月 21 日的数据使用标注格式 `version: 3`、`image_size: [1280, 720]` 和
`coordinate_space: "full_image_xyxy_pixels"`，每帧可标 `pipette_tip`（已装的吸头）、
`vial_mouth`（试剂瓶口）、`plate_well`（孔板左上角小孔）。没有标注的对象跳过框的交叉熵。
使用上面相同的 `bbox.py` 和 `train.py` 入口，前者会检查标注图像尺寸和 episode/帧号。

## 输出

```text
run/
  training_manifest.json
  10000/
    params/                  # EMA 参数，原生 Orbax 格式
    train_state/             # 训练参数、Adam、EMA 等续训状态
    assets/                  # 58 维归一化值
    adapter/                 # 重建模型所需 Python 适配文件
    training_manifest.json  # 完整训练配置和数据契约
    workbench.json          # 供原框架读取的元数据，不包含部署程序
  COMPLETE.json             # 所有目标步数完成后生成
```

保留 checkpoint 元数据便于现有框架识别模型；本仓库本身不会连接机器人。
`infer.py` 仅用于从数据集取一帧做离线推理检查。

## 验证

```bash
# 镜像中需有 pytest；CPU 两个逻辑设备用于检查跨设备 loss 归约。
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  python -m pytest -q
```

测试范围及实际验证结果见 [验证说明](docs/VALIDATION.md)。
