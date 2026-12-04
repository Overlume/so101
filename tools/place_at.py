#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""把方块摆到任意指定像素点：实时告诉你往哪边挪、挪几厘米。

用法
----
  python place_at.py --target 192,158          # 拍一张，给出偏差
  python place_at.py --target 192,158 --watch  # 每秒刷新，边挪边看
  python place_at.py --targets 192,158 258,172 # 多个目标，报最近的那个

SX/SY 是粗标的像素/厘米，误差约 ±20%，只用于“大概挪多少”，
最终以“已进圈（|偏差| <= tol px）”为准。
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import scene_overlap as so

OUT = Path("./scene_checks")
SX, SY = 13.0, 8.0       # px/cm
TOL = 18                 # 进圈半径 px ≈ 1.4 cm


def one_shot(targets, tol, name):
    bgr = so.grab_live("/dev/so101_overhead", frames=8)
    if bgr is None:
        print("!! 抓不到 overhead 画面")
        return
    if bgr.shape[0] != 480 or bgr.shape[1] != 640:
        bgr = cv2.resize(bgr, (640, 480))
    _, c, area, _ = so.cube_info(bgr)
    vis = bgr.copy()

    for i, (tag, (tx, ty)) in enumerate(targets, 1):
        cv2.circle(vis, (int(tx), int(ty)), tol, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, tag, (int(tx) - 6, int(ty) - tol - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (int(tx) - 6, int(ty) - tol - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    if c is None:
        cv2.imwrite(str(OUT / "place_at.png"), vis)
        print("!! 没看到橙色方块")
        return

    cx, cy = float(c[0]), float(c[1])
    d = [np.hypot(cx - tx, cy - ty) for _, (tx, ty) in targets]
    k = int(np.argmin(d))
    tag, (tx, ty) = targets[k]
    dx, dy = cx - tx, cy - ty
    inside = d[k] <= tol

    cv2.circle(vis, (int(cx), int(cy)), 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.line(vis, (int(cx), int(cy)), (int(tx), int(ty)), (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, f"cube=({cx:.0f},{cy:.0f}) target {tag}=({tx},{ty}) d={d[k]:.0f}px",
                (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, f"cube=({cx:.0f},{cy:.0f}) target {tag}=({tx},{ty}) d={d[k]:.0f}px",
                (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "place_at.png"), vis)

    if inside:
        print(f"OK  {tag} 已在圈内（偏差 {d[k]:.0f}px ≈ {d[k]/13.0:.1f}cm）")
    else:
        lr = "右" if -dx > 0 else "左"
        fb = "近" if -dy > 0 else "远"
        print(f"->  {tag}: 往{lr}挪 {abs(dx)/SX:.1f}cm，往{fb}挪 {abs(dy)/SY:.1f}cm"
              f"   还差 {d[k]:.0f}px")
    print(f"   方块中心 ({cx:.0f},{cy:.0f})  ->  {OUT/'place_at.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=None, help="单个目标 x,y")
    ap.add_argument("--targets", nargs="*", default=None, help="多个目标 x1,y1 x2,y2")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()

    raw = args.targets or ([args.target] if args.target else [])
    if not raw:
        raise SystemExit("需要 --target 192,158 或 --targets x1,y1 x2,y2")
    targets = []
    for i, t in enumerate(raw, 1):
        xs = [v for v in str(t).replace(" ", "").split(",") if v]
        if len(xs) != 2:
            raise SystemExit(f"看不懂目标: {t}")
        targets.append((f"#{i}" if len(raw) > 1 else "T", (float(xs[0]), float(xs[1]))))
    for tag, (x, y) in targets:
        print(f"目标 {tag} = ({x:.0f},{y:.0f})")

    if args.watch:
        print("每秒刷新，Ctrl-C 退出。")
        try:
            while True:
                one_shot(targets, args.tol, "watch")
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[stop]")
    else:
        one_shot(targets, args.tol, "once")


if __name__ == "__main__":
    main()
