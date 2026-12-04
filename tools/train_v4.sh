#!/bin/bash
# 微调 act_v4：从 act_v3/080000 出发，在 v3（v2 + DAgger 干预）上微调 2 万步
# 用法：bash tools/train_v4.sh
set -e

BASE=/home/overlume/so101/so101-act-real
RUN=act_v4
OUT="$BASE/models/act-output/$RUN"
LOG="$BASE/models/act-output/$RUN.log"     # 日志放同级，不能放进 OUT（lerobot 要求 OUT 不存在）

if [ -e "$OUT" ]; then
  echo "!! 输出目录已存在：$OUT"
  echo "   微调是全新 run，不能 resume。确认可删后执行： rm -rf $OUT"
  exit 1
fi

mkdir -p "$BASE/models/act-output"

source /home/overlume/miniconda3/etc/profile.d/conda.sh
conda activate so101
cd ./

lerobot-train \
  --dataset.repo_id=overlume/grab_orange_cube_v3 \
  --dataset.root=$BASE/datasets/grab_orange_cube_v3 \
  --policy.path=$BASE/models/act-output/act_v3/checkpoints/080000/pretrained_model \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-6 \
  --output_dir=$OUT \
  --job_name=$RUN \
  --batch_size=8 \
  --num_workers=4 \
  --steps=20000 \
  --save_freq=5000 \
  2>&1 | tee "$LOG"
