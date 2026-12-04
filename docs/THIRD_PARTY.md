# 第三方来源

- Hugging Face LeRobot： https://github.com/huggingface/lerobot ，Apache-2.0。
- `patches/lerobot_record-empty-episode.patch`：从本机 LeRobot 工作树导出的录制流程补丁；基线 commit 记录在 `configs/environment.json`。补丁只增加空 episode 的跳过逻辑，保留原上游版权和许可证。
- SmolVLA 官方模型： https://huggingface.co/lerobot/smolvla_base 。本仓库不再分发模型权重；使用或另行发布时需遵守模型页的许可说明。
