#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""离线诊断：把策略放到某个"起点条件"下（数据集里真实的一帧），
看它预测的第一段动作和示范差多少。用来分辨：
  A) 模型本身在这类起点条件上就预测错
  B) 模型预测对，但真实闭环执行时跑偏
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

CKPT = "/home/overlume/so101/so101-act-real/models/act-output/act_v3/checkpoints/080000/pretrained_model"
ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"
SCAN = "./scene_checks/cube_start_scan.json"
NAMES = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]
TARGETS = {"P1": (192, 158), "P2": (258, 172), "P3": (307, 228),
           "P4": (176, 228), "P5": (255, 120)}


def load_episodes(root):
    base = Path(root) / "meta" / "episodes"
    frames = []
    for f in sorted(base.rglob("*.parquet")):
        frames.append(pd.read_parquet(f))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("episode_index").reset_index(drop=True)


def main():
    cfg = PreTrainedConfig.from_pretrained(CKPT)
    pol = ACTPolicy.from_pretrained(CKPT)
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=CKPT)
    pol.eval()
    pol.to("cuda" if torch.cuda.is_available() else "cpu")
    ds = LeRobotDataset("overlume/grab_orange_cube_v2", root=ROOT)
    eps = load_episodes(ROOT)

    scan = json.loads(Path(SCAN).read_text())
    start = {}
    for r in scan:                       # [{ep:0,x:..,y:..,area:..}, ...]
        if isinstance(r, dict) and "x" in r:
            start[int(r["ep"])] = (float(r["x"]), float(r["y"]))

    print(f"episodes: {len(eps)}  scan starts: {len(start)}")
    for tag, (tx, ty) in TARGETS.items():
        cands = [(np.hypot(x - tx, y - ty), ep) for ep, (x, y) in start.items()]
        if not cands:
            continue
        cands.sort()
        for dist, ep in cands[:2]:
            row = eps[eps.episode_index == ep]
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
                chunk = pol.predict_action_chunk(batch)
                act = post(chunk)[0].float().cpu().numpy()

            n = min(100, int(row.iloc[0]["length"]) - 1)
            gt = np.stack([ds[i0 + k]["action"].numpy() for k in range(0, n, 10)])
            st = item["observation.state"].numpy()

            print(f"\n=== {tag} target({tx},{ty}) -> ep{ep} (cube {start[ep][0]:.0f},{start[ep][1]:.0f}, "
                  f"{dist:.0f}px away) frames={n}")
            print("  state :", " ".join(f"{v:7.1f}" for v in st))
            print("  gt[0] :", " ".join(f"{v:7.1f}" for v in gt[0]))
            print("  pred[0]:", " ".join(f"{v:7.1f}" for v in act[0]))
            print("  pred[-1]:", " ".join(f"{v:7.1f}" for v in act[-1]))
            print("  gt[-1] :", " ".join(f"{v:7.1f}" for v in gt[-1]))
            print(f"  |pred[0]-gt[0]| max={np.abs(act[0]-gt[0]).max():.1f}deg")
            print(f"  travel pred={np.abs(act[-1]-st).max():.0f}deg  gt={np.abs(gt[-1]-st).max():.0f}deg")


if __name__ == "__main__":
    sys.exit(main())
