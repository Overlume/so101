#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""p_fix_probe.py — 把 P 从 16 调到 32，机械臂端到端到底挪了多少像素？

做法：把从臂开到数据集的 place 平均位姿（不碰方块，夹爪悬在黑垫上方），
分别在 P=16 / P=32 下停住，读回实际关节角 + 拍 overhead，量"夹爪最低点"的像素位移。
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import pose_compare as pc
import scene_overlap as so
from robust_io import read_pose_bus

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"
OUT = Path("./scene_checks")
PAD = (301.3, 328.0)          # 当前实测黑垫中心
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YEL = (0, 255, 255)


def set_p(robot, p: int, torque: int = 500):
    for m in robot.bus.motors:
        robot.bus.write("P_Coefficient", m, int(p))
        robot.bus.write("Max_Torque_Limit", m, int(torque))


def grab(rb, tries: int = 6):
    for _ in range(tries):
        try:
            fr = so.grab_live("/dev/so101_overhead", frames=10)
        except Exception as exc:
            print("  grab err:", type(exc).__name__, exc)
            fr = None
        if fr is not None:
            return fr
        time.sleep(0.3)
    raise RuntimeError("overhead camera 打不开")


def white_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 2] > 160) & (hsv[:, :, 1] < 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m


def gripper_tip(img, roi):
    """ROI 里"白色夹爪"的最低点：取最下面 6 行白像素的平均位置。"""
    x0, y0, x1, y1 = roi
    m = white_mask(img)[y0:y1, x0:x1]
    ys, xs = np.where(m > 0)
    if len(ys) < 60:
        return None, 0
    ymax = ys.max()
    sel = ys >= ymax - 6
    return (float(xs[sel].mean()) + x0, float(ys[sel].mean()) + y0), int(m.sum())


def annotate(img, roi, tip, text, path):
    vis = img.copy()
    cv2.rectangle(vis, (roi[0], roi[1]), (roi[2], roi[3]), YEL, 1)
    if tip:
        cv2.drawMarker(vis, (int(tip[0]), int(tip[1])), GREEN,
                       cv2.MARKER_CROSS, 18, 2)
        cv2.putText(vis, f"{tip[0]:.0f},{tip[1]:.0f}", (int(tip[0]) + 10, int(tip[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv2.LINE_AA)
    so.label(vis, text)
    cv2.imwrite(str(path), vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="place")
    ap.add_argument("--samples", type=int, default=12)
    a = ap.parse_args()

    stats, used, skipped, _, _ = pc.collect(ROOT, a.samples, None)
    target = stats[a.phase]["mean"]
    print(f"目标 {a.phase} 位姿 ({stats[a.phase]['n']} 集平均):",
          np.round(target, 2).tolist())

    robot = pc.open_arm("/dev/so101_follower", "so_follower", CALIB)
    rb = None
    names = [f"{m}.pos" for m in robot.bus.motors]

    try:
        print("当前 P:", robot.bus.read("P_Coefficient", robot.bus.motors[0]))
    except Exception as exc:
        print("读 P 失败:", exc)

    try:
        roi = (int(PAD[0] - 150), int(PAD[1] - 170), int(PAD[0] + 150), int(PAD[1] + 40))
        res = {}
        for p in (16, 32):
            set_p(robot, p)
            pc.go_to(robot, names, target, seconds=2.5)
            time.sleep(1.2)
            got = read_pose_bus(robot, names)
            img = grab(rb)
            tip, area = gripper_tip(img, roi)
            res[p] = {"deg": got, "tip": tip, "area": area}
            print(f"  P={p:2d}  实际 {np.round(got, 2).tolist()}")
            print(f"        偏离目标 {np.round(got - target, 2).tolist()}  max={abs(got-np.asarray(target)).max():.2f}")
            print(f"        夹爪最低点 {tip}  白像素 {area}")
            annotate(img, roi, tip, f"P={p}", OUT / f"pfix_P{p}.png")
            if p == 16:
                first_img = img
        set_p(robot, 16)   # 还原
    finally:
        robot.disconnect()

    d16, d32 = res[16], res[32]
    print("\n=== 结果 ===")
    if d16["tip"] and d32["tip"]:
        dx = d32["tip"][0] - d16["tip"][0]
        dy = d32["tip"][1] - d16["tip"][1]
        print(f"P=16 → P=32，夹爪最低点位移 (dx={dx:+.1f}, dy={dy:+.1f}) px  |d|={np.hypot(dx,dy):.1f}")
        dd = np.asarray(d32["deg"]) - np.asarray(d16["deg"])
        print(f"关节差 (P32 - P16): {np.round(dd, 2).tolist()}")
        arm = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]
        for i, n in enumerate(arm):
            if abs(dd[i]) > 0.2:
                print(f"   {n:6s} {dd[i]:+5.2f}°  →  {np.hypot(dx,dy):.1f}px / 合计")
        json.dump({"P16": {"deg": list(map(float, d16['deg'])), "tip": d16['tip']},
                   "P32": {"deg": list(map(float, d32['deg'])), "tip": d32['tip']},
                   "delta_px": [dx, dy]},
                  open(OUT / "pfix_probe.json", "w"), ensure_ascii=False, indent=2)
        print(f"图: {OUT}/pfix_P16.png  {OUT}/pfix_P32.png")
    else:
        print("夹爪检测失败，看 pfix_P16.png / pfix_P32.png 调 ROI")


if __name__ == "__main__":
    main()
