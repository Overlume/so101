# 环境与硬件

以下为原实验机记录。其他机器需要调整项目根目录、conda 路径和设备绑定。

| 项目 | 设置 |
|---|---|
| 真机项目 | `/home/overlume/so101/so101-act-real` |
| LeRobot 源码 | `/home/overlume/lerobot` |
| conda 环境 | `so101` |
| 从臂端口 / 标定 ID | `/dev/so101_follower` / `so_follower` |
| 主臂端口 / 标定 ID | `/dev/so101_leader` / `so_leader` |
| 俯视相机 / 腕部相机 | `/dev/so101_overhead` / `/dev/so101_wrist` |
| 相机格式 | MJPG，640×480，30 FPS |
| 从臂标定目录 | `~/.cache/huggingface/lerobot/calibration/robots/so_follower` |

WSL 中需先完成 USB 转发。设备名依赖原机器 udev 规则，不保证其他机器存在同名设备。

```bash
conda activate so101
python -m pip install -e '/home/overlume/lerobot[smolvla]'
python -m pip check
ls -l /dev/so101_follower /dev/so101_overhead /dev/so101_wrist
```

SmolVLA extra 会增加或调整依赖。需要保留 ACT 环境时，可先执行 `conda create -n so101-smolvla --clone so101`，再在克隆环境安装。

`patches/lerobot_record-empty-episode.patch` 是原机器 LeRobot 的未提交差异。新机器如需复现，在匹配的 LeRobot 基线上先执行 `git apply --check /path/to/patch`，确认后再应用；原机器已有补丁，不要重复应用。
