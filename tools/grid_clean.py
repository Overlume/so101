import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
# -*- coding: utf-8 -*-
"""生成「照着摆」的标点图：9 个大号编号标记 + 相对黑垫的物理距离。

输出:
  scene_checks/boundary_grid_clean.png  —— 只有 9 个大标记（主图，照着摆）
  scene_checks/boundary_grid_ruler.png  —— 加 25px 网格 + 相邻间距标注
"""
import json
from pathlib import Path

import cv2
import numpy as np

import scene_overlap as so

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "scene_checks"
OUT.mkdir(exist_ok=True)

SX = 13.0     # px / cm 水平（方块 3cm 在画面里约 40px 宽）
SY = 8.0      # px / cm 垂直（斜视角压缩，约 0.6 倍）

RECS = json.load(open(OUT / "cube_start_scan.json"))
PTS = np.array([(r["x"], r["y"]) for r in RECS if not np.isnan(r["x"])])

PAD = (312, 335)      # 黑垫中心（上次实测）
XS = [159, 225, 291, 324]
YS = [116, 144, 200, 256]

# 9 个自动挑出的补录点（按行排，便于念）
TARGETS = [(324, 144), (291, 256), (159, 256), (225, 256),
           (291, 200), (159, 200), (159, 116), (225, 144), (225, 200)]
TARGETS = sorted(TARGETS, key=lambda p: (p[1], p[0]))


def draw_marker(vis, x, y, idx, color=(0, 0, 255), r=17):
    cv2.circle(vis, (x, y), r, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(vis, (x, y), r, color, 3, cv2.LINE_AA)
    t = str(idx)
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.putText(vis, t, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, color, 2, cv2.LINE_AA)


def main():
    img = so.grab_live("/dev/so101_overhead")
    if img is None:
        raise SystemExit("打不开 /dev/so101_overhead")

    # ---------- 主图：只有大标记 ----------
    vis = img.copy()
    cv2.circle(vis, PAD, 27, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, "PAD", (PAD[0] - 16, PAD[1] + 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1, cv2.LINE_AA)
    for k, (x, y) in enumerate(TARGETS, 1):
        draw_marker(vis, x, y, k)
    cv2.putText(vis, "place cube CENTER inside each circle", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, "place cube CENTER inside each circle", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "boundary_grid_clean.png"), vis)

    # ---------- 参考图：网格 + 间距 ----------
    vis2 = img.copy()
    for x in range(100, 400, 25):
        cv2.line(vis2, (x, 60), (x, 470), (120, 120, 120), 1)
    for y in range(60, 480, 25):
        cv2.line(vis2, (100, y), (400, y), (120, 120, 120), 1)
    cv2.circle(vis2, PAD, 27, (0, 255, 0), 2, cv2.LINE_AA)
    for k, (x, y) in enumerate(TARGETS, 1):
        draw_marker(vis2, x, y, k, r=14)
    # 相邻点间距（cm，粗估）
    for i in range(len(TARGETS)):
        for j in range(i + 1, len(TARGETS)):
            (x1, y1), (x2, y2) = TARGETS[i], TARGETS[j]
            d = np.hypot(x2 - x1, y2 - y1)
            if d < 75:
                cv2.line(vis2, (x1, y1), (x2, y2), (0, 165, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "boundary_grid_ruler.png"), vis2)

    # ---------- 控制台对照表 ----------
    print(f"{'#':>2} {'画面(x,y)':>14} {'相对黑垫 左右':>14} {'相对黑垫 前后':>14}  40px内现有")
    for k, (x, y) in enumerate(TARGETS, 1):
        lr = (x - PAD[0]) / SX
        fb = (y - PAD[1]) / SY
        n = int((np.hypot(PTS[:, 0] - x, PTS[:, 1] - y) <= 40).sum())
        print(f"{k:>2}  ({x:3d},{y:3d})  {lr:+7.1f}cm  {'右' if lr > 0 else '左':<1}"
              f"   {fb:+7.1f}cm  {'后' if fb > 0 else '前':<1}   {n:>3} 条")
    print("\n相邻间距:")
    for i, a in enumerate(TARGETS):
        d = [(np.hypot(a[0] - b[0], a[1] - b[1]), j + 1) for j, b in enumerate(TARGETS) if b != a]
        d.sort()
        print(f"  #{i+1} 最近的邻居 #{d[0][1]}  相距 {d[0][0]:.0f}px ≈ "
              f"{d[0][0]/np.hypot(SX, SY):.1f}cm")
    print(f"\n-> {OUT/'boundary_grid_clean.png'}\n-> {OUT/'boundary_grid_ruler.png'}")
    print("(cm 为粗估：水平 13px/cm、垂直 8px/cm，误差约 ±20%)")


if __name__ == "__main__":
    main()
