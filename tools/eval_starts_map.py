#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""把评测用的 5 个起点 A-E 画在当前的 overhead 画面里，方便照着摆方块。

用法:
    python eval_starts_map.py            # 拍一张当前画面并标注
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import scene_overlap as so

HERE = Path("./")
OUT = HERE / "scene_checks"

STARTS = [("A", (240, 200)), ("B", (273, 151)), ("C", (155, 169)),
          ("D", (201, 120)), ("E", (175, 246))]
PAD = (312.3, 335.3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bgr = so.grab_live("/dev/so101_overhead")
    if bgr is None:
        print("拿不到 overhead 画面"); sys.exit(1)

    vis = bgr.copy()
    for name, (x, y) in STARTS:
        cv2.circle(vis, (int(x), int(y)), 19, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(x), int(y)), 19, (0, 0, 220), 3, cv2.LINE_AA)
        cv2.putText(vis, name, (int(x) - 11, int(y) + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.95, (0, 0, 220), 2, cv2.LINE_AA)

    cv2.circle(vis, (int(PAD[0]), int(PAD[1])), 24, (0, 200, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, "PAD", (int(PAD[0]) - 22, int(PAD[1]) + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2, cv2.LINE_AA)

    cv2.putText(vis, "place cube CENTER inside a red circle", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, "place cube CENTER inside a red circle", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)

    out = OUT / "eval_starts.png"
    cv2.imwrite(str(out), vis)
    print("写出:", out)
    for name, (x, y) in STARTS:
        d = ((x - PAD[0]) ** 2 + (y - PAD[1]) ** 2) ** 0.5
        print(f"  {name}({x},{y})  距黑垫 {d/13.0:.1f}cm")


if __name__ == "__main__":
    main()
