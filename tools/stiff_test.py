#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""stiff_test.py — 同一目标位姿下，不同 P / 扭矩上限，看肘部能追到多少

目的：判断 grasp/place 位姿下约 4° 的 elbow 残差是
      「重力下垂」（提高刚度能压下去）还是「机械固定偏置」（提刚度也没用）。

用法：
    python stiff_test.py                       # 对比 P=16/24/32
    python stiff_test.py --pose place
    python stiff_test.py --ref-episode 78      # 用某一集的真实位姿当目标
"""
import argparse
import time

import numpy as np
from pathlib import Path

import pose_compare as pc

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
NAMES = [f"{j}.pos" for j in JOINTS]
CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"


def measure(robot, target, settle=2.5, samples=25):
    pc.go_to(robot, NAMES, target, seconds=2.2, hz=60.0)
    time.sleep(settle)
    vals = [pc.read_live(robot, NAMES) for _ in range(samples)]
    arr = np.array(vals)
    return arr.mean(axis=0) - np.asarray(target, dtype=float), arr.std(axis=0)


def set_gains(robot, p, torque=None):
    bus = robot.bus
    for j in JOINTS:
        bus.write("P_Coefficient", j, int(p))
        if torque is not None:
            bus.write("Max_Torque_Limit", j, int(torque))
    time.sleep(0.3)


def run(pose_name, ref_episode, port, rid):
    root = Path(pc.DEFAULT_ROOT)
    stats, used, skipped, data, per_ep = pc.collect(root, 20, None)
    if ref_episode is not None:
        if ref_episode not in per_ep:
            raise SystemExit(f"ep{ref_episode} 相位不可用")
        target = np.array(per_ep[ref_episode][pose_name], dtype=float)
        print(f"目标 = ep{ref_episode} 的 {pose_name} 位姿")
    else:
        target = np.array(stats[pose_name]["mean"], dtype=float)
        print(f"目标 = {pose_name} 相位平均位姿（{len(used)} 集）")
    print("目标:", " ".join(f"{v:7.2f}" for v in target))
    start = np.array(stats["start"]["mean"], dtype=float)

    robot = pc.open_arm(port, rid, CALIB)
    rows = []
    try:
        for p, tq in [(16, 500), (24, 500), (32, 500), (32, 800)]:
            set_gains(robot, p, tq)
            pc.go_to(robot, NAMES, start, seconds=2.0)      # 每次从原位出发，接近方向一致
            time.sleep(0.8)
            res, jit = measure(robot, target)
            rows.append((p, tq, res, jit))
            print(f"\nP={p:2d}  扭矩上限={tq}")
            for i, j in enumerate(JOINTS):
                mark = "   <<<" if abs(res[i]) > 2.0 else ""
                print(f"   {j:14s} 残差 {res[i]:+7.2f}°   抖动 {jit[i]:5.2f}°{mark}")
            print(f"   max|残差| = {np.abs(res).max():5.2f}°")

        print("\n=== 汇总 ===")
        print(f"{'设置':<16}{'elbow残差':>12}{'max|残差|':>12}{'max抖动':>10}")
        for p, tq, res, jit in rows:
            print(f"P={p:<2d} torque={tq:<4d}{res[2]:+11.2f}°{np.abs(res).max():11.2f}°{jit.max():9.2f}°")
    finally:
        try:
            set_gains(robot, 16, 500)
            print("\n已恢复 P=16 / 扭矩 500（下次 connect 也会被 configure() 重写）")
        except Exception as exc:
            print("恢复参数失败:", exc)
        robot.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="grasp", choices=("start", "grasp", "place", "end"))
    ap.add_argument("--ref-episode", type=int, default=None)
    ap.add_argument("--port", default="/dev/so101_follower")
    ap.add_argument("--id", default="so_follower")
    args = ap.parse_args()
    run(args.pose, args.ref_episode, args.port, args.id)


if __name__ == "__main__":
    main()
