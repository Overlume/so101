#!/bin/bash
# 微调 act_v5：从 act_v3/080000 出发，在「v3 + 新腕部相机 20 条」合并集上微调 1 万步
# 用法：bash tools/train_v5.sh
# 说明：
#   * 先跑 merge 生成 datasets/grab_orange_cube_v3b（见 HANDOFF §8 P6-B）
#   * 数据量是 v3 的 1.14 倍，20k 步会明显过拟合，1 万步 + 每 2.5k 存档即可
#   * 训练 loss 看不出相机偏移是否被修正，必须真机评 10 次
set -e

BASE=/home/overlume/so101/so101-act-real
RUN=act_v5
DS=grab_orange_cube_v3b
OUT="$BASE/models/act-output/$RUN"
LOG="$BASE/models/act-output/$RUN.log"     # 日志放同级，不能放进 OUT（lerobot 要求 OUT 不存在）

if [ -e "$OUT" ]; then
  echo "!! 输出目录已存在：$OUT"
  echo "   微调是全新 run，不能 resume。确认可删后执行： rm -rf $OUT"
  exit 1
fi
if [ ! -d "$BASE/datasets/$DS/meta" ]; then
  echo "!! 找不到数据集：$BASE/datasets/$DS"
  echo "   先按 HANDOFF §8 P6-B 用 lerobot-edit-dataset --operation.type=merge 生成"
  exit 1
fi

mkdir -p "$BASE/models/act-output"

source /home/overlume/miniconda3/etc/profile.d/conda.sh
conda activate so101
cd ./

lerobot-train \
  --dataset.repo_id=overlume/$DS \
  --dataset.root=$BASE/datasets/$DS \
  --policy.path=$BASE/models/act-output/act_v3/checkpoints/080000/pretrained_model \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-6 \
  --output_dir=$OUT \
  --job_name=$RUN \
  --batch_size=8 \
  --num_workers=4 \
  --steps=10000 \
  --save_freq=2500 \
  2>&1 | tee "$LOG"
