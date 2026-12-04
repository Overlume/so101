#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""P1 死点诊断：对比"方块在 P1 附近"的示范抓取位姿 vs 全数据分布 vs 标定限位。"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

import pose_compare as pc

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
CAL = json.loads(Path("/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower/so_follower.json").read_text())
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

scan = json.loads(Path("./scene_checks/cube_start_scan.json").read_text())
P1 = np.array([201.0, 149.0])
near = [(it["ep"], it["x"], it["y"], np.hypot(it["x"] - P1[0], it["y"] - P1[1])) for it in scan]
near = [t for t in near if t[3] <= 20]
near.sort(key=lambda t: t[3])
print(f"P1(201,149) 20px 内示范 {len(near)} 条: {[(e, round(d,1)) for e,_,_,d in near]}")

data = pc.load_data(ROOT)
groups = {int(k): v for k, v in data.groupby("episode_index", sort=True)}

def deg(raw, j):
    lo, hi = CAL[NAMES[j]]["range_min"], CAL[NAMES[j]]["range_max"]
    return (raw - (lo + hi) / 2) * 360 / 4095

rows = []
for e, _, _, _ in near:
    if e not in groups:
        continue
    sts = np.stack(groups[e]["observation.state"].to_list())
    ph = pc.episode_phases(sts)
    if ph is None:
        continue
    rows.append(sts[ph["grasp"]])
G = np.array(rows)
print(f"\n这些示范的抓取帧位姿 ({len(G)} 条)  mean / min / max:")
for j, n in enumerate(NAMES):
    print(f"  {n:14s} mean {G[:,j].mean():8.2f}   min {G[:,j].min():8.2f}   max {G[:,j].max():8.2f}")

# 全数据集抓取位姿 + 标定限位换算
stats, used, skipped, _, _ = pc.collect(ROOT, 40, None)
print(f"\n全数据集抓取位姿均值 (n={stats['grasp']['n']}):")
for j, n in enumerate(NAMES):
    print(f"  {n:14s} {stats['grasp']['mean'][j]:8.2f}")

print("\n标定范围换算成度（lo/mid/hi）:")
for j, n in enumerate(NAMES):
    lo = deg(CAL[n]["range_min"], j)
    hi = deg(CAL[n]["range_max"], j)
    print(f"  {n:14s} [{lo:8.2f}, {hi:8.2f}]  (可用跨度 {hi-lo:7.2f}°)")
