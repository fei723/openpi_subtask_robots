# openpi

## Tianji + Sharpa training RTC

云效维护分支：`feat/tianji-sharpa-training-rtc`。使用现有 JAX π0.5 训练链路，输入三路 RGB、
62维 measured state 和任务文本；动作标签为 LeRobot 的 `action.left_wrist_pose`、
`action.right_wrist_pose` 及遥操作手部目标。模型 H32，训练逐样本采样 D=0..16 的干净前缀，
只计算其后缀的 flow loss。逐位置 adaRMS 不改变预训练参数结构。

新实验默认从 `/mnt/data/zsh/code/model/openpi/pi05_base/params` 初始化，重新建立优化器、
学习率与步数；默认10个实际 loader epoch，每轮保存。每批数据单独计算归一化。
同一实验断点续训才使用 `--resume`。RTC 配置只支持 `scripts/train.py` 的 JAX 后端。

```bash
source env.sh
export PYTHONPATH="$PWD/src:$PWD"
export TIANJI_LEROBOT_COLLECTION=/path/to/frozen/dataset.json
export TIANJI_ASSETS_DIR=/mnt/data/zsh/runs/TJ_sharpa/openpi/rtc/assets
export TIANJI_CHECKPOINT_DIR=/mnt/data/zsh/runs/TJ_sharpa/openpi/rtc/checkpoints
python scripts/compute_norm_stats.py --config-name pi05_tianji_sharpa_lerobot_rtc --num-workers 0
python scripts/train.py pi05_tianji_sharpa_lerobot_rtc --exp-name task_rtc --batch-size 64 --fsdp-devices 4
python scripts/serve_tianji.py --checkpoint-dir /path/to/checkpoint
```

DLC 上仍将未完成的检查点写本地暂存，按 `DLC_LOCAL_RUN` / `DLC_ARCHIVE_ROOT` 归档已关闭文件。
外部服务输出始终是 world 坐标下绝对腕部目标和绝对手角；RTC 的模型内部使用当前 state 的相对腕部表示。
请求可附 `rtc/inference_delay=D`、`rtc/action_prefix=(D,62)`，内容必须是已经承诺执行的绝对目标。
服务会使用本次 state 重新做相对变换/归一化，并在去噪中固定这 D 步；冷启动可省略两项。
每个检查点的 `assets/policy_profile.json` 保存模型模式、H/D 和原始初始化路径，服务自动恢复这些参数。

openpi holds open-source models and packages for robotics, published by the [Physical Intelligence team](https://www.physicalintelligence.company/).

Currently, this repo contains three types of models:
- the [π₀ model](https://www.physicalintelligence.company/blog/pi0), a flow-based vision-language-action model (VLA).
- the [π₀-FAST model](https://www.physicalintelligence.company/research/fast), an autoregressive VLA, based on the FAST action tokenizer.
- the [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05), an upgraded version of π₀ with better open-world generalization trained with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation). Note that, in this repository, we currently only support the flow matching head for both $\pi_{0.5}$ training and inference.

For all models, we provide _base model_ checkpoints, pre-trained on 10k+ hours of robot data, and examples for using them out of the box or fine-tuning them to your own datasets.

This is an experiment: $\pi_0$ was developed for our own robots, which differ from the widely used platforms such as [ALOHA](https://tonyzhaozh.github.io/aloha/) and [DROID](https://droid-dataset.github.io/), and though we are optimistic that researchers and practitioners will be able to run creative new experiments adapting $\pi_0$ to their own platforms, we do not expect every such attempt to be successful. All this is to say: $\pi_0$ may or may not work for you, but you are welcome to try it and see!

## Updates

- [Sept 2025] We released PyTorch support in openpi.
- [Sept 2025] We released pi05, an upgraded version of pi0 with better open-world generalization.
- [Sept 2025]: We have added an [improved idle filter](examples/droid/README_train.md#data-filtering) for DROID training.
- [Jun 2025]: We have added [instructions](examples/droid/README_train.md) for using `openpi` to train VLAs on the full [DROID dataset](https://droid-dataset.github.io/). This is an approximate open-source implementation of the training pipeline used to train pi0-FAST-DROID. 


## Requirements

To run the models in this repository, you will need an NVIDIA GPU with at least the following specifications. These estimations assume a single GPU, but you can also use multiple GPUs with model parallelism to reduce per-GPU memory requirements by configuring `fsdp_devices` in the training config. Please also note that the current training script does not yet support multi-node training.

| Mode               | Memory Required | Example GPU        |
| ------------------ | --------------- | ------------------ |
| Inference          | > 8 GB          | RTX 4090           |
| Fine-Tuning (LoRA) | > 22.5 GB       | RTX 4090           |
| Fine-Tuning (Full) | > 70 GB         | A100 (80GB) / H100 |

The repo has been tested with Ubuntu 22.04, we do not currently support other operating systems.

## Installation

When cloning this repo, make sure to update submodules:

```bash
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git

# Or if you already cloned the repo:
git submodule update --init --recursive
```

We use [uv](https://docs.astral.sh/uv/) to manage Python dependencies. See the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/) to set it up. Once uv is installed, run the following to set up the environment:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

NOTE: `GIT_LFS_SKIP_SMUDGE=1` is needed to pull LeRobot as a dependency.

**Docker**: As an alternative to uv installation, we provide instructions for installing openpi using Docker. If you encounter issues with your system setup, consider using Docker to simplify installation. See [Docker Setup](docs/docker.md) for more details.




## Model Checkpoints

### Base Models
We provide multiple base VLA model checkpoints. These checkpoints have been pre-trained on 10k+ hours of robot data, and can be used for fine-tuning.

| Model        | Use Case    | Description                                                                                                 | Checkpoint Path                                |
| ------------ | ----------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| $\pi_0$      | Fine-Tuning | Base [π₀ model](https://www.physicalintelligence.company/blog/pi0) for fine-tuning                | `gs://openpi-assets/checkpoints/pi0_base`      |
| $\pi_0$-FAST | Fine-Tuning | Base autoregressive [π₀-FAST model](https://www.physicalintelligence.company/research/fast) for fine-tuning | `gs://openpi-assets/checkpoints/pi0_fast_base` |
| $\pi_{0.5}$    | Fine-Tuning | Base [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05) for fine-tuning    | `gs://openpi-assets/checkpoints/pi05_base`      |

### Fine-Tuned Models
We also provide "expert" checkpoints for various robot platforms and tasks. These models are fine-tuned from the base models above and intended to run directly on the target robot. These may or may not work on your particular robot. Since these checkpoints were fine-tuned on relatively small datasets collected with more widely available robots, such as ALOHA and the DROID Franka setup, they might not generalize to your particular setup, though we found some of these, especially the DROID checkpoint, to generalize quite broadly in practice.

| Model                    | Use Case    | Description                                                                                                                                                                                              | Checkpoint Path                                       |
| ------------------------ | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| $\pi_0$-FAST-DROID       | Inference   | $\pi_0$-FAST model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): can perform a wide range of simple table-top manipulation tasks 0-shot in new scenes on the DROID robot platform | `gs://openpi-assets/checkpoints/pi0_fast_droid`       |
| $\pi_0$-DROID            | Fine-Tuning | $\pi_0$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): faster inference than $\pi_0$-FAST-DROID, but may not follow language commands as well                                | `gs://openpi-assets/checkpoints/pi0_droid`            |
| $\pi_0$-ALOHA-towel      | Inference   | $\pi_0$ model fine-tuned on internal [ALOHA](https://tonyzhaozh.github.io/aloha/) data: can fold diverse towels 0-shot on ALOHA robot platforms                                                          | `gs://openpi-assets/checkpoints/pi0_aloha_towel`      |
| $\pi_0$-ALOHA-tupperware | Inference   | $\pi_0$ model fine-tuned on internal [ALOHA](https://tonyzhaozh.github.io/aloha/) data: can unpack food from a tupperware container                                                                                                             | `gs://openpi-assets/checkpoints/pi0_aloha_tupperware` |
| $\pi_0$-ALOHA-pen-uncap  | Inference   | $\pi_0$ model fine-tuned on public [ALOHA](https://dit-policy.github.io/) data: can uncap a pen                                                                                                          | `gs://openpi-assets/checkpoints/pi0_aloha_pen_uncap`  |
| $\pi_{0.5}$-LIBERO      | Inference   | $\pi_{0.5}$ model fine-tuned for the [LIBERO](https://libero-project.github.io/datasets) benchmark: gets state-of-the-art performance (see [LIBERO README](examples/libero/README.md)) | `gs://openpi-assets/checkpoints/pi05_libero`      |
| $\pi_{0.5}$-DROID      | Inference / Fine-Tuning | $\pi_{0.5}$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/) with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation): fast inference and good language-following | `gs://openpi-assets/checkpoints/pi05_droid`      |


By default, checkpoints are automatically downloaded from `gs://openpi-assets` and are cached in `/storages/liweile/.cache/openpi` when needed. You can overwrite the download path by setting the `OPENPI_DATA_HOME` environment variable.




## Running Inference for a Pre-Trained Model

Our pre-trained model checkpoints can be run with a few lines of code (here our $\pi_0$-FAST-DROID model):
```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")

# Create a trained policy.
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference on a dummy example.
example = {
    "observation/exterior_image_1_left": ...,
    "observation/wrist_image_left": ...,
    ...
    "prompt": "pick up the fork"
}
action_chunk = policy.infer(example)["actions"]
```
You can also test this out in the [example notebook](examples/inference.ipynb).

We provide detailed step-by-step examples for running inference of our pre-trained checkpoints on [DROID](examples/droid/README.md) and [ALOHA](examples/aloha_real/README.md) robots.

**Remote Inference**: We provide [examples and code](docs/remote_inference.md) for running inference of our models **remotely**: the model can run on a different server and stream actions to the robot via a websocket connection. This makes it easy to use more powerful GPUs off-robot and keep robot and policy environments separate.

**Test inference without a robot**: We provide a [script](examples/simple_client/README.md) for testing inference without a robot. This script will generate a random observation and run inference with the model. See [here](examples/simple_client/README.md) for more details.





## Fine-Tuning Base Models on Your Own Data

We will fine-tune the $\pi_{0.5}$ model on the [LIBERO dataset](https://libero-project.github.io/datasets) as a running example for how to fine-tune a base model on your own data. We will explain three steps:
1. Convert your data to a LeRobot dataset (which we use for training)
2. Defining training configs and running training
3. Spinning up a policy server and running inference

### 1. Convert your data to a LeRobot dataset

We provide a minimal example script for converting LIBERO data to a LeRobot dataset in [`examples/libero/convert_libero_data_to_lerobot.py`](examples/libero/convert_libero_data_to_lerobot.py). You can easily modify it to convert your own data! You can download the raw LIBERO dataset from [here](https://huggingface.co/datasets/openvla/modified_libero_rlds), and run the script with:

```bash
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/libero/data
```

**Note:** If you just want to fine-tune on LIBERO, you can skip this step, because our LIBERO fine-tuning configs point to a pre-converted LIBERO dataset. This step is merely an example that you can adapt to your own data.

### 2. Defining training configs and running training

To fine-tune a base model on your own data, you need to define configs for data processing and training. We provide example configs with detailed comments for LIBERO below, which you can modify for your own dataset:

- [`LiberoInputs` and `LiberoOutputs`](src/openpi/policies/libero_policy.py): Defines the data mapping from the LIBERO environment to the model and vice versa. Will be used for both, training and inference.
- [`LeRobotLiberoDataConfig`](src/openpi/training/config.py): Defines how to process raw LIBERO data from LeRobot dataset for training.
- [`TrainConfig`](src/openpi/training/config.py): Defines fine-tuning hyperparameters, data config, and weight loader.

We provide example fine-tuning configs for [π₀](src/openpi/training/config.py), [π₀-FAST](src/openpi/training/config.py), and [π₀.₅](src/openpi/training/config.py) on LIBERO data.

Before we can run training, we need to compute the normalization statistics for the training data. Run the script below with the name of your training config:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

Now we can kick off training with the following command (the `--overwrite` flag is used to overwrite existing checkpoints if you rerun fine-tuning with the same config):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

The command will log training progress to the console and save checkpoints to the `checkpoints` directory. You can also monitor training progress on the Weights & Biases dashboard. For maximally using the GPU memory, set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` before running training -- this enables JAX to use up to 90% of the GPU memory (vs. the default of 75%).

**Note:** We provide functionality for *reloading* normalization statistics for state / action normalization from pre-training. This can be beneficial if you are fine-tuning to a new task on a robot that was part of our pre-training mixture. For more details on how to reload normalization statistics, see the [norm_stats.md](docs/norm_stats.md) file.

### 3. Spinning up a policy server and running inference

Once training is complete, we can run inference by spinning up a policy server and then querying it from a LIBERO evaluation script. Launching a model server is easy (we use the checkpoint for iteration 20,000 for this example, modify as needed):

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

This will spin up a server that listens on port 8000 and waits for observations to be sent to it. We can then run an evaluation script (or robot runtime) that queries the server.

For running the LIBERO eval in particular, we provide (and recommend using) a Dockerized workflow that handles both the policy server and the evaluation script together. See the [LIBERO README](examples/libero/README.md) for more details.

If you want to embed a policy server call in your own robot runtime, we have a minimal example of how to do so in the [remote inference docs](docs/remote_inference.md).



### More Examples

We provide more examples for how to fine-tune and run inference with our models on the ALOHA platform in the following READMEs:
- [ALOHA Simulator](examples/aloha_sim)
- [ALOHA Real](examples/aloha_real)
- [UR5](examples/ur5)

## PyTorch Support

openpi now provides PyTorch implementations of π₀ and π₀.₅ models alongside the original JAX versions! The PyTorch implementation has been validated on the LIBERO benchmark (both inference and finetuning). A few features are currently not supported (this may change in the future):

- The π₀-FAST model
- Mixed precision training
- FSDP (fully-sharded data parallelism) training
- LoRA (low-rank adaptation) training
- EMA (exponential moving average) weights during training

### Setup
1. Make sure that you have the latest version of all dependencies installed: `uv sync`

2. Double check that you have transformers 4.53.2 installed: `uv pip show transformers`

3. Apply the transformers library patches:
   ```bash
   cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
   ```

This overwrites several files in the transformers library with necessary model changes: 1) supporting AdaRMS, 2) correctly controlling the precision of activations, and 3) allowing the KV cache to be used without being updated.

**WARNING**: With the default uv link mode (hardlink), this will permanently affect the transformers library in your uv cache, meaning the changes will survive reinstallations of transformers and could even propagate to other projects that use transformers. To fully undo this operation, you must run `uv cache clean transformers`.

### Converting JAX Models to PyTorch

To convert a JAX model checkpoint to PyTorch format:

```bash
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config name> \
    --output_path /path/to/converted/pytorch/checkpoint
```

### Running Inference with PyTorch

The PyTorch implementation uses the same API as the JAX version - you only need to change the checkpoint path to point to the converted PyTorch model:

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = "/path/to/converted/pytorch/checkpoint"

# Create a trained policy (automatically detects PyTorch format)
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference (same API as JAX)
action_chunk = policy.infer(example)["actions"]
```

### Policy Server with PyTorch

The policy server works identically with PyTorch models - just point to the converted checkpoint directory:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_droid \
    --policy.dir=/path/to/converted/pytorch/checkpoint
```

### Finetuning with PyTorch

To finetune a model in PyTorch:

1. Convert the JAX base model to PyTorch format:
   ```bash
   uv run examples/convert_jax_model_to_pytorch.py \
       --config_name <config name> \
       --checkpoint_dir /path/to/jax/base/model \
       --output_path /path/to/pytorch/base/model
   ```

2. Specify the converted PyTorch model path in your config using `pytorch_weight_path`

3. Launch training using one of these modes:

```bash
# Single GPU training:
uv run scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>

# Example:
uv run scripts/train_pytorch.py debug --exp_name pytorch_test
uv run scripts/train_pytorch.py debug --exp_name pytorch_test --resume  # Resume from latest checkpoint

# Multi-GPU training (single node):
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>

# Example:
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume

# Multi-Node Training:
uv run torchrun \
    --nnodes=<num_nodes> \
    --nproc_per_node=<gpus_per_node> \
    --node_rank=<rank_of_node> \
    --master_addr=<master_ip> \
    --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>
```

### Precision Settings

JAX and PyTorch implementations handle precision as follows:

**JAX:**
1. Inference: most weights and computations in bfloat16, with a few computations in float32 for stability
2. Training: defaults to mixed precision: weights and gradients in float32, (most) activations and computations in bfloat16. You can change to full float32 training by setting `dtype` to float32 in the config.

**PyTorch:**
1. Inference: matches JAX -- most weights and computations in bfloat16, with a few weights converted to float32 for stability
2. Training: supports either full bfloat16 (default) or full float32. You can change it by setting `pytorch_training_precision` in the config. bfloat16 uses less memory but exhibits higher losses compared to float32. Mixed precision is not yet supported.

With torch.compile, inference speed is comparable between JAX and PyTorch.

## Troubleshooting

We will collect common issues and their solutions here. If you encounter an issue, please check here first. If you can't find a solution, please file an issue on the repo (see [here](CONTRIBUTING.md) for guidelines).

| Issue                                     | Resolution                                                                                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `uv sync` fails with dependency conflicts | Try removing the virtual environment directory (`rm -rf .venv`) and running `uv sync` again. If issues persist, check that you have the latest version of `uv` installed (`uv self update`). |
| Training runs out of GPU memory           | Make sure you set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` (or higher) before running training to allow JAX to use more GPU memory. You can also use `--fsdp-devices <n>` where `<n>` is your number of GPUs, to enable [fully-sharded data parallelism](https://engineering.fb.com/2021/07/15/open-source/fsdp/), which reduces memory usage in exchange for slower training (the amount of slowdown depends on your particular setup). If you are still running out of memory, you may want to consider disabling EMA.        |
| Policy server connection errors           | Check that the server is running and listening on the expected port. Verify network connectivity and firewall settings between client and server.                                            |
| Missing norm stats error when training    | Run `scripts/compute_norm_stats.py` with your config name before starting training.                                                                                                          |
| Dataset download fails                    | Check your internet connection. For HuggingFace datasets, ensure you're logged in (`huggingface-cli login`).                                                                                 |
| CUDA/GPU errors                           | Verify NVIDIA drivers are installed correctly. For Docker, ensure nvidia-container-toolkit is installed. Check GPU compatibility. You do NOT need CUDA libraries installed at a system level --- they will be installed via uv. You may even want to try *uninstalling* system CUDA libraries if you run into CUDA issues, since system libraries can sometimes cause conflicts. |
| Import errors when running examples       | Make sure you've installed all dependencies with `uv sync`. Some examples may have additional requirements listed in their READMEs.                    |
| Action dimensions mismatch                | Verify your data processing transforms match the expected input/output dimensions of your robot. Check the action space definitions in your policy classes.                                  |
| Diverging training loss                            | Check the `q01`, `q99`, and `std` values in `norm_stats.json` for your dataset. Certain dimensions that are rarely used can end up with very small `q01`, `q99`, or `std` values, leading to huge states and actions after normalization. You can manually adjust the norm stats as a workaround. |


## Tianji + Sharpa bimanual adaptation

The `feat/tianji-sharpa-bimanual` branch consumes processed LeRobot **v2.1** mother data. Each sample uses
`[left xyz3, left column-pair Rot6D6, left hand22, right xyz3, right column-pair Rot6D6, right hand22]`.
`observation.state` is measured absolute TCP/hand state; `action` is the recorded absolute commanded target.
Positions use metres and joints use radians. Rot6D is `[R[:,0], R[:,1]]`. There is no atomic-skill channel.

The capture protocol is now **released v1.0.0**, defined by
[`configs/tianji_sharpa/capture_contract.json`](configs/tianji_sharpa/capture_contract.json).
[`features.json`](configs/tianji_sharpa/features.json) is the v2.1 writer input;
[`example_frame.json`](configs/tianji_sharpa/example_frame.json) is a synthetic numeric example;
[`hand_reference.json`](configs/tianji_sharpa/hand_reference.json) defines canonical hand angle origins/axes.
These artifacts are identical across all three policy repositories. Hardware models, SDKs, URDF and calibration
references are optional provenance. The producer maps its hardware into the protocol; the consumer never requires
the producer's SDK or URDF. This supersedes the previous unpublished draft.

Use `build_features()` for tuple shapes, or convert JSON `shape` lists to tuples before calling the pinned writer.
Copy the contract to `DATASET_DIR/meta/capture_contract.json`. Record one entry per episode in
`meta/capture_episodes.jsonl`: episode_index, session_id, task_index and outcome(success/failure/unknown).
The standard info/tasks/episodes/episodes_stats metadata and indices are generated by the v2.1 writer.
`observation.joints` is measured `[left arm7, left hand22, right arm7, right hand22]`.
`action.joints` is optional, contains actual joint commands, and its feature must be added explicitly when available.
Hand blocks must agree with state/action respectively within 1e-4 rad. Raw 58D joint vectors never substitute for EE62.

The base frame is fixed per episode: origin is the midpoint between arm mounting bases at episode start,
+X robot forward horizontally, +Z opposite gravity, +Y=Z cross X (robot left).
The rigid TCP is at the hand wrist mounting plane center: +Z toward middle MCP in the palm plane,
+X outward dorsal normal, +Y=Z cross X. Both measured and commanded poses use this TCP/frame.
R maps TCP vectors into base coordinates; Rot6D concatenates the FIRST TWO COLUMNS, not rows.
Hand q0..21 follow the named joints and zero/positive-axis definitions in the supplied reference;
left/right are robot sides. Do not assume SDK order, signs or degree units match.

RGB keys are observation.images.head/left_hand/right_hand. CHW metadata accompanies HWC uint8 RGB arrays.
Deform keys are left_tactile/right_tactile: five horizontal square grayscale-RGB tiles, thumb to pinky,
tile top toward fingertip and tile right along +pad X. Fixed-calibration intensity d in [0,1] becomes round(255*d),
with zero no-contact baseline; no per-frame min/max. Raw sensor RGB is not a deformation map.
F6 is left30 then right30, Fx/Fy/Fz/Mx/My/Mz per finger, N and N*m, environmental wrench ON the finger.
Each distal pad frame has +Z outward, +Y toward fingertip, +X=Y cross Z; compressive Fz is negative.
Raw bit depth/ranges can be archived separately. RGB defaults to360x640 and deform to240x1200;
other even resolutions are allowed only when consistently declared in the contract and info.json.
All videos are H.264 MP4 at30fps, one decoded frame per Parquet row.

Rows use timestamp=n/30 and contiguous frame_index from0. New required vectors are
observation.source_timestamp11, observation.available_timestamp11, observation.valid11,
action.command_timestamp4 and action.valid4. See features.json for exact stream order.
Observation source <= availability <= row timestamp; state/joints/deform/F6 age <=50ms, RGB <=100ms.
Action is the accepted/clipped/filtered absolute target assigned to that cycle, not the next measured state;
its command timestamp cannot exceed the next cycle boundary. A recorded held target retains its original timestamp.
Missing/stale/invalid data ends the episode; resume in a new episode. No interior-frame deletion or zero fillers.
Tasks are nonempty <=512-character instructions and remain constant within an episode.
Store session_id for split grouping and compute model-specific normalization on training episodes only.
Physical calibration, sensor identity, force units and latest-sample correctness remain the producer's responsibility;
the validator checks machine-observable conformance and cannot establish physical truth from recorded numbers.

Write capture files, conversion outputs and training checkpoints on a local filesystem, then upload
finished artifacts to OSS. Virtual environments and caches also belong outside the OSS worktree.


For OpenPI, `pi05_tianji_sharpa_bimanual` uses action_dim62, horizon50, three active RGB views and
max_token_len512. Each wrist action is relative to its own measured TCP at the chunk start; output
transforms return absolute 62D commands. Rot6D quantile ranges are fixed to [-1,1].
The `ActionDimCheckpointWeightLoader` retains the PI0.5 backbone and freshly initializes only
incompatible action input/output projection tensors; other missing or incompatible backbone tensors fail.
Use the JAX trainer with the downloaded Orbax base checkpoint; this initialization path does not convert
the base weights to PyTorch. Compute normalization from the training episodes only.

```bash
# Activate this project's independent uv environment first.
export TIANJI_DATASET_DIR="${TRAIN_DATASET_DIR}"
export OPENPI_PRETRAIN_PARAMS="${MODEL_ROOT}/openpi/pi05_base/params"
export TIANJI_CHECKPOINT_DIR="${LOCAL_RUN_ROOT}/openpi"
uv run --no-sync scripts/compute_norm_stats.py --config-name pi05_tianji_sharpa_bimanual
uv run --no-sync scripts/train.py pi05_tianji_sharpa_bimanual --exp-name=tianji_trial
# Serve a trained checkpoint, not the incompatible original 32D base checkpoint:
uv run --no-sync scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_tianji_sharpa_bimanual --policy.dir="${TRAINED_CHECKPOINT}"
```

Regression: `python -m pytest src/openpi/policies/tianji_sharpa_policy_test.py src/openpi/policies/sharpa_policy_test.py`.
Validation includes two independently rotated TCP anchors, three image masks, full 62D state tokenization,
strict projection migration and a small PI0.5 flow-loss forward/backward test. The actual pi05_base checkpoint
was restored and matched against the full 62D model's abstract parameter tree: 51 tensors, three fresh action
projection tensors, all other tensors compatible. This is not a full-data training or real-robot success claim.


### Capture protocol commands

```bash
# Activate this project environment; create producer templates in a new directory.
python -m openpi.shared.tianji_sharpa --output-dir "${PROTOCOL_OUTPUT_DIR}"
# Before training/conversion, validate all numeric rows, tasks and decoded video frames.
python -m openpi.shared.tianji_sharpa --validate-dataset "${DATASET_DIR}"
```

Use H.264 explicitly when the pinned writer would otherwise default to AV1. Do not write generated files
over the release templates; for alternate resolutions call build_features/build_contract with matching shapes.


### Native Tianji/Sharpa MCAP

`pi05_tianji_sharpa_mcap` reads portable ROS2 MCAP directly. Copy
`configs/tianji_sharpa/native_mcap.json`, set the recording paths and task instructions,
and declare each complete episode as `train` or `validation`. Paths are relative to
the manifest. OpenPI reads training episodes; no LeRobot conversion is needed.

```bash
source env.sh
export TIANJI_MCAP_MANIFEST="${NATIVE_MANIFEST}"
python scripts/compute_norm_stats.py --config-name pi05_tianji_sharpa_mcap --num-workers 0
python scripts/train.py pi05_tianji_sharpa_mcap --exp-name=tianji_native
```

The project dataset constructs 30Hz/H50 windows. It uses recorded model-world
`EE_0/EE_1` poses, SDK hand angles in radians, and FK of submitted command targets.
This profile defaults to head RGB only; absent wrist views receive false model masks.
For three-view training, set `NativeTianjiMcapDataConfig.rgb_views` to
`("head", "left_wrist", "right_wrist")`. The DLC launcher exposes this as
`--rgb-views head left_wrist right_wrist`; it passes the selection to the training
child and records it in the run metadata. Actual wrist RGB streams are required.
All selected cameras use their ROS header timestamps and a 100ms age limit.
The 62D state/action layout, H50 window and model architecture stay the same.
It has distinct normalization assets from the earlier LeRobot/TCP profile.
Source-time sampling selects the latest non-future record; stale observations,
failed SDK submissions and incomplete action windows are excluded. RGB headers
are acquisition-time references; native host timestamps are callback-time proxies.
Receipt times remain accessible in the reader for latency analysis, but this path
does not simulate online image delivery delay.

For a view-only comparison on the same recordings and episode split, reuse the
baseline's train-only state/action normalization; RGB uses fixed pixel scaling.

For paired open-loop evaluation, pass the same `--selection` to each checkpoint
with `scripts/eval_tianji_mcap.py`. Select three-camera inputs explicitly with
`--rgb-views head left_wrist right_wrist`; the default remains head only.
The evaluator checks all selected cameras at every frozen observation time,
enables their model masks and scores absolute EE62 command predictions over the
common first 16 steps. Missing or stale wrist frames cause an error rather than
camera substitution. Compare physical-unit errors on identical observations and
targets; these offline errors do not measure closed-loop task success.
Additional stale-camera filtering may exclude observation anchors, which should
be reported with the new run. Each new native checkpoint saves its view selection
in `assets/tianji_sharpa_mcap/input_profile.json`. `scripts/serve_tianji.py`
reads this file automatically and requires the corresponding wrist image fields;
older checkpoints without the file keep their original head-only behavior.

`openpi.shared.tianji_mcap.McapEpisode.tactile_history` exposes original per-finger
RAW, DEFORM and F6 records without downsampling. OpenPI currently uses RGB/state
inputs; reading the archive does not add a tactile encoder to its architecture.
