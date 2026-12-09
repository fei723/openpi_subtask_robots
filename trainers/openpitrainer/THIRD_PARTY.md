# 来源与第三方许可

训练适配代码提取自 MolinxDeployer 本地工作树（基础提交
`9d85c1684b52768f599d857bf31a3cb2398cfcb9`），仅保留单服务器 OpenPI JAX π0.5
训练所需代码。无机器人驱动、服务端、工作流、RL、数据清洗或私有数据。

`vendor/openpi` 保留框架当前使用的 OpenPI 源码与 trained RTC 修改，
不是重新下载的其他版本。来源：https://github.com/Physical-Intelligence/openpi 。
其 Apache-2.0 许可证见 `vendor/openpi/LICENSE`，Gemma 相关条款见
`vendor/openpi/LICENSE_GEMMA.txt`。保留上游核心包，以免破坏训练导入依赖；
本项目训练入口只支持 JAX π0.5。

LeRobot 使用镜像内依赖；原训练环境锁定版本对应提交
`0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。完整依赖锁定参考
`vendor/openpi/uv.lock`，无需在已有训练镜像内重新安装 CUDA/JAX。
