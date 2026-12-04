#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""离线验证 infer_act.py 的 --trim_pause 在真实"开局观测"上会跳过多少帧。

对若干集的第一帧（手臂在起始位姿、方块在起点）推理一次，打印：
  span         = chunk 首尾最大关节差（度）
  static_prefix= 与首帧差 <1.0° 的连续帧数（infer_act 的诊断口径）
  trim         = 与首帧差 >2.0° 的第一帧（infer_act 的 --trim_thresh 口径，上限 60）
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

CKPT = "/home/overlume/so101/so101-act-real/models/act-output/act_v3/checkpoints/080000/pretrained_model"
ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"
THRESH = 2.0
CAP = 60
EPS = [0, 20, 40, 60, 80, 100, 113]


def main():
    cfg = PreTrainedConfig.from_pretrained(CKPT)
    pol = ACTPolicy.from_pretrained(CKPT)
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=CKPT)
    pol.eval()
    pol.to("cuda" if torch.cuda.is_available() else "cpu")
    ds = LeRobotDataset("overlume/grab_orange_cube_v1", root=ROOT) if False else \
        LeRobotDataset("overlume/grab_orange_cube_v2", root=ROOT)

    base = Path(ROOT) / "meta" / "episodes"
    df = pd.concat([pd.read_parquet(f) for f in sorted(base.rglob("*.parquet"))],
                   ignore_index=True).sort_values("episode_index").reset_index(drop=True)

    print(f"{'ep':>4} {'frames':>6} {'span':>7} {'static':>6} {'trim':>5} {'exceed@':>8}")
    rows = []
    for ep in EPS:
        row = df[df.episode_index == ep]
        if row.empty:
            continue
        i0 = int(row.iloc[0]["dataset_from_index"])
        item = ds[i0]
        batch = {
            "observation.state": item["observation.state"].unsqueeze(0),
            "observation.images.overhead": item["observation.images.overhead"].unsqueeze(0),
            "observation.images.wrist": item["observation.images.wrist"].unsqueeze(0),
            "task": [item["task"]],
        }
        batch = pre(batch)
        with torch.no_grad():
            act = post(pol.predict_action_chunk(batch))[0].float().cpu().numpy()
        span = float(np.abs(act[-1] - act[0]).max())
        dev = np.abs(act - act[0]).max(axis=1)
        dead = 0
        for a in act:
            if np.abs(a - act[0]).max() < 1.0:
                dead += 1
            else:
                break
        mv = np.where(dev > THRESH)[0]
        trim = int(min(mv[0], CAP)) if len(mv) else 0
        ex = f"{mv[0]}" if len(mv) else "none"
        print(f"{ep:4d} {int(row.iloc[0]['length']):6d} {span:7.1f} {dead:6d} {trim:5d} {ex:>8}")
        rows.append((ep, trim))

    trims = [t for _, t in rows]
    print(f"\n可跳帧: {trims}  均值 {np.mean(trims):.1f} 中位 {np.median(trims):.0f}")
    print("=> trim 生效时，每个 chunk 实际执行的是跳过开头静止段后的 30 步")
    print("   若 trim=0（chunk 本身几乎不动），说明策略判断“不用动”，不是卡住")


if __name__ == "__main__":
    main()
