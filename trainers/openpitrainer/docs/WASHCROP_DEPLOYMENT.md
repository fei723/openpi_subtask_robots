# Tianji + Sharpa WashCrop 真机部署

## 任务3：右腕裁剪、左腕禁用

WashCrop 接收头部 RGB、原始右腕 RGB 和 58 维真实关节角。服务端从 checkpoint 中读取相机配置，将右腕的 `1280×720` RGB 裁成 `x=0, y=160, w=500, h=500`，再交给模型的 `224×224` 图像变换。左腕关闭。已裁好的 `500×500` RGB 也可传入。

服务端从 OpenpiTrainer 推理环境启动，对机器人网段提供服务时填服务器地址。

```bash
cd trainers/openpitrainer
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD/vendor/openpi/packages/openpi-client/src"
python scripts/sharpa_pi05/serve_washcrop.py \
  --checkpoint /path/to/washcrop/epoch5.5 --host 0.0.0.0 --port 8000
```

权重目录包含 `params/`、`assets/`、`training_manifest.json` 和 `big_vision/paligemma_tokenizer.model`。服务在预热成功后开放 `/healthz`。缺少本地 tokenizer 时，可用 `--assets-root` 指定包含 `big_vision/` 的缓存根目录。

在现有的 RxTianjiSharpa ROS 环境启动 `pi05_washcrop_rxmotion.py`，沿用真机启动脚本的 `PYTHONPATH`，其中包含 RxTianjiSharpa 项目根目录及 `latency_probe.py`。保留相邻的 `pi05_washcrop_rxmotion.json`。连接后用 `m` 进入推理。默认使用 RxMotion dry run。通过 dry run 确认观测和预测后，使用现有的 joint executor，并在客户端显式传 `--execute`。客户端沿用原有的暂停、executor 使能和观测新鲜度检查。

```bash
python scripts/sharpa_pi05/pi05_washcrop_rxmotion.py --host MODEL_SERVER --port 8000
```

WebSocket 请求为 `{"images": {"head_color": RGB, "right_wrist_color": RGB}, "state": measured_joint_state, "prompt": "Attach a pipette tip with the right hand"}`。响应 `actions` 的形状为 `[50, 58]`，单位为 rad，状态与动作都按左臂 7、左手 22、右臂 7、右手 22 排列。

服务端还接受可选的 `action_prefix`，由调用方传入与本次观测时间对齐、已提交执行的 `K×58` 绝对动作，`1 ≤ K ≤ 10`。它用 checkpoint 的动作统计量归一化，再送入 trained RTC clean-prefix sampler。当前 RxMotion 启动器走原有串行 joint 节点。RTC 自动排队仍需 RxMotion 关节模式的调度适配。

## T04 washed-v5：右腕原图＋右腕局部

任务4新版本保留头部原图、右腕原图，在原左腕槽位放置右腕
`x=0,y=160,w=500,h=500` 的裁剪图，三个模型图像mask均为true。
数据集实际保存500×500左槽视频，其视频分片编号、时间偏移和时间质量掩码均来自右腕。
训练读取已落盘裁剪图，不重复裁剪；推理只需头部和原始720p右腕，从同一右腕帧生成局部。
`camera_sources={"left_wrist_color":"right_wrist_color"}` 随checkpoint保存。
同一服务入口支持这版映射，并从checkpoint的dataset.tasks取得默认任务指令。

```bash
python adapter/serve_washcrop.py --checkpoint /path/to/task4/checkpoint --port 8000
# 在现有RxTianjiSharpa环境，只启动客户端，默认仍为dry run：
python adapter/pi05_task4_rightcrop_rxmotion.py --host MODEL_SERVER --port 8000
```

新checkpoint会随adapter附带服务端、客户端启动器和两路物理相机配置。
任务4数据入口是 `data/TJ_sharpa/t04_aspirate_dispense-washed-v5-rightfull-rightcrop500/`，
基于动作字段修正后重新清洗的v5：462条来源、577个片段、427748帧。
新训练使用原始 `pi05_base`、fresh optimizer/schedule/step，4卡H20/global64，
10个实际epoch，每0.25epoch保存（按实际drop-last loader向上取整）。

任务4的缓存准备与读取验证入口为工作空间的
`data/TJ_sharpa/tools/validate_task4_dual_right_view.py`。它读取新数据集
`meta/training_selection.json` 和 `meta/temporal_quality.json`，使用本分支
`prepare.py`、`dataset.py` 生成独立关节58维缓存和归一化统计。

## T03 demo：左槽局部＋右槽全图＋BBox

任务3的此视角版本保留头部原图、右腕原图，将已有右腕500×500裁剪图放到左腕模型槽位。
三路模型图像mask均为true；物理相机仍只需要头部和原始720p右腕。
`camera_sources={"left_wrist_color":"right_wrist_color"}`，裁剪仍为`[0,160,500,500]`。
服务端和RxMotion客户端沿用`serve_washcrop.py`、`pi05_washcrop_rxmotion.py`。
它们从同一原始右腕帧生成左槽crop，保留右槽全图；训练读取已落盘crop。

BBox schema4将监督相机指定为`left_wrist_color`。沿用schema2的两个对象和全部500×500像素坐标，
查询明确指向close-up图像。读取器会验证左槽映射、crop尺寸及右槽全图，避免把crop坐标用于全图。
schema1/2/3的既有行为保持可读取。坐标辅助损失仍与动作上下文隔离。

新实验从原始发布`pi05_base`开始，fresh optimizer/schedule/update计数，
4卡H20、每卡16/global64，10个实际epoch，每0.2实际epoch保存，首个更新额外验证完整归档。

## Openbag：三路全图＋头部袋口BBox

openbag为独立任务，使用头部、左腕、右腕三路完整RGB。数据保持原始导出数值，
仅通过逐字段源时钟掩码排除无效观测/目标；全部源episode保留。
训练器读取schema5、camera=head_color、对象bag_top_opening。
原始JSON的分片帧号先映射为episode内帧号，inclusive右下角转换为exclusive（x2+1,y2+1），
再应用与图像一致的224居中补边和PaliGemma坐标量化。
来源是给定检测/追踪伪标注；保留原始review标记，不额外筛置信度，也不为null追踪分数补值。

此全图模型使用通用`infer.py:load_policy`，输入三路物理相机；
右腕crop专用的`serve_washcrop.py`协议不用于openbag。
训练从原始pi05_base开始，fresh optimizer/schedule，4 H20/global64，
10实际epoch，每0.2epoch保存，另检查首个更新的完整checkpoint归档。
