#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""把落点误差换算到"相对黑垫"的坐标，去掉相机视角平移的影响。"""
import glob
import numpy as np
import pandas as pd

PAD_NOW = np.array([301.3, 328.0])                       # 当前实时画面里的黑垫
REL_TARGET = np.array([321.8 - 312.3, 325.0 - 334.8])    # 数据集落点相对黑垫 (+9.5,-9.8)
print(f"数据集落点相对黑垫: ({REL_TARGET[0]:+.1f},{REL_TARGET[1]:+.1f}) px")

print(f"\n{'run':18s} {'ckpt':7s} {'n':>3s}  {'落点(绝对)':>17s}  {'相对黑垫':>15s}  {'误差':>15s}  {'|err| px':>8s} cm")
for f in sorted(glob.glob("./results/*/trials.csv")):
    df = pd.read_csv(f)
    if "end_x" not in df.columns or len(df) < 10:
        continue
    run = f.split("/")[-2]
    for ck, g in df.groupby("checkpoint"):
        ok = g[g["verdict"].astype(str).str.upper().str.startswith("SUC")]
        if len(ok) == 0:
            continue
        cxy = ok[["end_x", "end_y"]].to_numpy(dtype=float).mean(axis=0)
        rel = cxy - PAD_NOW
        err = rel - REL_TARGET
        d = float(np.hypot(*err))
        print(f"{run:18s} {int(ck):<7d} {len(ok):3d}  ({cxy[0]:6.1f},{cxy[1]:6.1f})  "
              f"({rel[0]:+6.1f},{rel[1]:+6.1f})  ({err[0]:+6.1f},{err[1]:+6.1f})  {d:6.1f} {d/13.3:5.2f}")
