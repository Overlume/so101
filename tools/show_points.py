#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""show_points.py — 把 5 个评测起点画到当前 overhead 画面上，并叠上 119 条示范的起点云。"""
import json
from pathlib import Path

import cv2
import numpy as np

import scene_overlap as so

OUT = Path("./scene_checks")
SCAN = OUT / "cube_start_scan.json"

EVAL = [("P1", 201, 149), ("P2", 279, 166), ("P3", 327, 218),
        ("P4", 196, 225), ("P5", 267, 113)]


def main():
    img = so.grab_live("/dev/so101_overhead", frames=12)
    pts = json.loads(SCAN.read_text())
    demo = np.array([[p["x"], p["y"]] for p in pts], dtype=float)
    print(f"示范起点 {len(demo)} 条，范围 x[{demo[:,0].min():.0f},{demo[:,0].max():.0f}] "
          f"y[{demo[:,1].min():.0f},{demo[:,1].max():.0f}]")

    vis = img.copy()
    # 示范起点云
    for x, y in demo:
        cv2.circle(vis, (int(x), int(y)), 3, (80, 200, 80), -1, cv2.LINE_AA)

    for name, x, y in EVAL:
        dd = np.hypot(demo[:, 0] - x, demo[:, 1] - y)
        n40 = int((dd <= 40).sum())
        n25 = int((dd <= 25).sum())
        hi = name == "P1"
        color = (0, 0, 255) if hi else (255, 0, 0)
        r = 26 if hi else 14
        th = 3 if hi else 2
        cv2.circle(vis, (x, y), r, color, th, cv2.LINE_AA)
        cv2.drawMarker(vis, (x, y), color, cv2.MARKER_CROSS, 10, 1)
        cv2.putText(vis, f"{name}", (x - 12, y - r - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, f"{name}", (x - 12, y - r - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, color, 1, cv2.LINE_AA)
        cv2.putText(vis, f"{n25}/{n40}", (x - 14, y + r + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, f"{n25}/{n40}", (x - 14, y + r + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
        print(f"  {name} ({x},{y})  25px内 {n25} 条 / 40px内 {n40} 条  最近 {dd.min():.0f}px")

    # 图例
    cv2.putText(vis, "green = 119 demo starts   red = P1 (fails 0/2)   blue = P2-P5",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, "green = 119 demo starts   red = P1 (fails 0/2)   blue = P2-P5",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "n25/n40 = demos within 25 / 40 px", (8, 456),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, "n25/n40 = demos within 25 / 40 px", (8, 456),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    p = OUT / "eval_points.png"
    cv2.imwrite(str(p), vis)
    print("图:", p)


if __name__ == "__main__":
    main()
