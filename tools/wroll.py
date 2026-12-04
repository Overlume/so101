#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""P1 附近示范的 wrist_roll 是否双峰（确定性 ACT 会把双峰平均成错误朝向）。"""
import json
import numpy as np
from pathlib import Path

import pose_compare as pc

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
NAMES = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]
scan = json.loads(Path("./scene_checks/cube_start_scan.json").read_text())
data = pc.load_data(ROOT)
groups = {int(k): v for k, v in data.groupby("episode_index", sort=True)}

def grasp_pose(e):
    if e not in groups:
        return None
    sts = np.stack(groups[e]["observation.state"].to_list())
    ph = pc.episode_phases(sts)
    return None if ph is None else sts[ph["grasp"]]

pos = {it["ep"]: (it["x"], it["y"]) for it in scan}
targets = {"P1(201,149)": (201, 149), "P2(279,166)": (279, 166),
           "P3(327,218)": (327, 218), "P4(196,225)": (196, 225),
           "P5(267,113)": (267, 113), "全局": None}

rows = {}
for it in scan:
    g = grasp_pose(it["ep"])
    if g is not None:
        rows[it["ep"]] = g

for name, t in targets.items():
    if t is None:
        eps = list(rows)
    else:
        d = {e: np.hypot(pos[e][0] - t[0], pos[e][1] - t[1]) for e in rows if e in pos}
        eps = [e for e, dist in sorted(d.items(), key=lambda kv: kv[1]) if dist <= 40]
    if not eps:
        print(f"{name}: 无示范"); continue
    G = np.array([rows[e] for e in eps])
    w = G[:, 4]
    print(f"\n{name}  {len(eps)} 条示范 (40px 内)")
    print(f"  wroll 均值 {w.mean():7.1f}  std {w.std():6.1f}  min {w.min():7.1f}  max {w.max():7.1f}")
    bins = [(-180, -90), (-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90), (90, 180)]
    hist = [int(((w >= lo) & (w < hi)).sum()) for lo, hi in bins]
    print("  wroll 分布:", {f"{lo}~{hi}": c for (lo, hi), c in zip(bins, hist) if c})
    print(f"  其它关节 mean: " + ", ".join(f"{NAMES[j]}={G[:,j].mean():.1f}" for j in range(6) if j != 4))
    # 用极简单峰近似（取众数区间中点）估计“确定性输出”会差多少
    k = int(np.argmax(hist))
    lo, hi = bins[k]
    mode_center = (lo + hi) / 2
    print(f"  wroll 极差 {w.max()-w.min():.0f}°  |  wflex std {G[:,3].std():.1f}  pan std {G[:,0].std():.1f}")
    print(f"  最多数区间 {lo}~{hi} (n={hist[k]})，中心 {mode_center:+.0f}°；"
          f"沿均值 {w.mean():+.0f}°，两者差 {abs(w.mean()-mode_center):.0f}°")
