# T03 WashCrop 真机部署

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
