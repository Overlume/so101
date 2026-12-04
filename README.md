# SO-101 桌面抓取实验：ACT 与 SmolVLA

基于 Hugging Face LeRobot，在 SO-101 真机上完成橙色方块抓取与放置。使用俯视和腕部双相机，整理了 ACT 部署、DAgger 人工干预采集、量化评测、相机诊断，以及 SmolVLA 微调和 rollout 方法。

## 演示视频

- [实验演示 1](media/demo-01.mp4)
- [实验演示 2](media/demo-02.mp4)

视频保留原始内容；具体 checkpoint 和试验编号未核实，不用视频推算成功率。

## 进展与结果

- ACT 已完成训练和真机部署。历史评测 `20261106_145557` 中，`act_v5/002500` 为 **15/20（75%）**，参见[原始记录](results/20261106_145557/summary_v2.md)。该轮有场景复位等协议问题，不能将筛选后的子集成功率当作一般成功率。
- SmolVLA 从 `lerobot/smolvla_base` 出发，在 `grab_orange_cube_v3b` 上微调 50000 步，每 10000 步保存。已核实最终配置和权重存在；尚无可发布的 SmolVLA 真机成功率，也不能据此宣称优于 ACT。
- 现有主数据集 164 集、67174 帧，主要为单一橙色方块抓放任务，使用内部任务标签。尚未验证自然语言多任务控制。

## 目录

```text
scripts/       ACT 推理、DAgger、评测和共享模块
tools/        历史训练及诊断工具
configs/       环境与设备、数据模型元数据
docs/         安装、使用、实验限制与历史专项记录
results/       历史评测 CSV、JSON 和报告
media/         两段原始演示视频
patches/       本地 LeRobot 录制补丁
```

参见[安装配置](docs/SETUP.md)、[训练与部署](docs/EXPERIMENTS.md)、[资产索引](docs/ASSETS.md)及[发布范围](docs/PUBLICATION.md)。

模型权重、训练数据、标定文件和缓存不在本仓库中，也没有已核实的公开资产下载地址。仅克隆仓库不能直接运行真机策略。

## 运行约定

从仓库根目录运行，例如 `python scripts/infer_act.py --help`。工具之间的同目录导入保留，`tools/` 可找到 `scripts/` 中的共享模块。结果路径调整到仓库的 `results/` 和 `scene_checks/`。原实验机的数据、模型和标定绝对路径仍保留，其他机器需按实际位置修改。部分历史工具引用已删除的数据集，不是开箱即用的稳定接口。

机械臂脚本会写串口并驱动设备，运行前检查代码、设备与工作范围。发布只做静态检查，没有重新执行硬件实验。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。第三方说明见 [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)。
