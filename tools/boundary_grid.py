import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
# -*- coding: utf-8 -*-
"""按「局部人口最少」自动挑 9 个补录位置，并画在当前 overhead 画面上。

候选位置限制在示范起点包围盒内（避免挑到机械臂够不到或训练里没有的区域），
用「40px 内的现有示范数」当人口密度，挑最稀疏的 9 个。
"""
import json
from pathlib import Path

import cv2
import numpy as np

import scene_overlap as so

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "scene_checks"
OUT.mkdir(exist_ok=True)

RAD = 40.0        # 人口统计半径
N_WANT = 9        # 需要几个补录点


def main():
    recs = json.load(open(OUT / "cube_start_scan.json"))
    pts = np.array([(r["x"], r["y"]) for r in recs if not np.isnan(r["x"])])
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    print(f"示范起点包围盒 x[{x0:.0f},{x1:.0f}] y[{y0:.0f},{y1:.0f}]  共 {len(pts)} 条")

    cand = [(x, y) for y in np.arange(y0 + 25, y1 - 10, 28) for x in np.arange(x0 + 25, x1 - 10, 33)]
    scored = []
    for (x, y) in cand:
        x, y = int(round(x)), int(round(y))
        n = int((np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= RAD).sum())
        scored.append((n, x, y))
    scored.sort()
    pick, used = [], []
    for n, x, y in scored:                      # 互相之间也拉开 45px
        if any(np.hypot(x - ux, y - uy) < 45 for ux, uy in used):
            continue
        pick.append((n, x, y))
        used.append((x, y))
        if len(pick) >= N_WANT:
            break

    print(f"\n自动挑出的 {len(pick)} 个补录点（括号内 = 40px 内现有示范数，越小越空缺）:")
    for k, (n, x, y) in enumerate(pick, 1):
        print(f"  #{k}  ({x:3d},{y:3d})   现有 {n} 条")

    img = so.grab_live("/dev/so101_overhead")
    if img is None:
        raise SystemExit("打不开 /dev/so101_overhead")
    vis = img.copy()
    for (x, y) in pts:
        cv2.circle(vis, (int(x), int(y)), 4, (0, 200, 0), -1, cv2.LINE_AA)
    for k, (n, x, y) in enumerate(pick, 1):
        cv2.circle(vis, (x, y), 11, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, str(k), (x - 5, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(vis, "GREEN = 101 existing starts", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, "BLUE 1-9 = sparsest spots (2 eps each)", (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1, cv2.LINE_AA)
    p = OUT / "boundary_grid.png"
    cv2.imwrite(str(p), vis)
    print(f"\n-> {p}")
    print("(1cm ≈ 13px，蓝圈半径 11px ≈ 0.8cm)")


if __name__ == "__main__":
    main()
