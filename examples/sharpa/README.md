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
