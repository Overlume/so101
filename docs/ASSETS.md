# 数据与模型索引

本仓库不含数据集或权重，也没有已核实的公开下载链接。`overlume/...` 是实验配置中的 repo_id，不代表对应 Hub 仓库已公开。

- 本地数据目录：`so101-act-real/datasets/`。
- ACT 权重目录：`so101-act-real/models/act-output/`。
- SmolVLA 权重目录：`so101-act-real/models/smolvla-output/`。
- 主数据集 `grab_orange_cube_v3b`：164 集、67174 帧、30 FPS；6 维关节动作与状态，overhead / wrist 两路图像。包含老腕部相机数据及 20 集新相机补采，不是多任务自然语言数据集。
- 任务标签：`so101_grab_orange_cube_v2`、`so101_grab_orange_cube`、`so101_grab_orange_cube_dagger`。
- SmolVLA 正式运行：`smolvla_50k_20261126_091028`；checkpoint 010000、020000、030000、040000、050000。

完整本地资产元数据见 `configs/assets.json`。同一模型的不同 checkpoint 有实验意义，不去重、不删除。未来如公开数据或权重，应另行上传 Hugging Face Hub，再在本页添加经过验证的链接。
