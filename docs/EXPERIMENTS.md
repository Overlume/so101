# 训练与部署

所有命令从仓库根目录运行。依赖安装和设备配置见 SETUP.md。

## ACT

```bash
conda activate so101
python scripts/infer_act.py --help
python scripts/infer_act.py --ckpt_root /home/overlume/so101/so101-act-real/models/act-output/act_v5/checkpoints --step 002500
```

第二条 Python 命令会驱动机械臂。评测工具默认 checkpoint 参数与 act_v5 不一致，必须显式传步数：

```bash
python scripts/eval_bench.py --checkpoints 002500 --trials 5 --duration 20
```

## SmolVLA

以下使用原实验机路径。正式训练输出目录必须不存在，示例使用时间戳避免覆盖已有模型。6 GB 显存以 batch=1、BF16 起步，实际可用性取决于环境和输入。

```bash
conda activate so101
export REAL=/home/overlume/so101/so101-act-real
RUN="smolvla_50k_$(date +%Y%m%d_%H%M%S)"
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=true --policy.train_expert_only=true \
  --policy.scheduler_decay_steps=50000 \
  --dataset.repo_id=overlume/grab_orange_cube_v3b \
  --dataset.root="$REAL/datasets/grab_orange_cube_v3b" \
  --dataset.video_backend=pyav \
  --rename_map='{"observation.images.overhead":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --accelerator.mixed_precision=bf16 --batch_size=1 --num_workers=2 \
  --steps=50000 --save_checkpoint=true --save_freq=10000 \
  --log_freq=100 --wandb.enable=false \
  --output_dir="$REAL/models/smolvla-output/$RUN" --job_name="$RUN"
```

现有 50000 步 checkpoint 的自主 rollout（会驱动机械臂）：

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=/home/overlume/so101/so101-act-real/models/smolvla-output/smolvla_50k_20261126_091028/checkpoints/050000/pretrained_model \
  --policy.device=cuda \
  --robot.type=so101_follower --robot.port=/dev/so101_follower --robot.id=so_follower \
  --robot.calibration_dir=/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower \
  --robot.cameras='{"overhead":{"type":"opencv","index_or_path":"/dev/so101_overhead","width":640,"height":480,"fps":30,"fourcc":"MJPG"},"wrist":{"type":"opencv","index_or_path":"/dev/so101_wrist","width":640,"height":480,"fps":30,"fourcc":"MJPG"}}' \
  --rename_map='{"observation.images.overhead":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --task="so101_grab_orange_cube_v2" --duration=20
```

任务标签保持与现有训练数据一致。换成自然语言描述属于泛化实验，不表示模型能完成未见任务；语言选择多个行为需要有相应指令与动作配对的数据。
