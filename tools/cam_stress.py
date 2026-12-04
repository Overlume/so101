import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""运动应力测试：让机械臂来回扫动关节，同时持续读两台相机。

目的
- cam_watch.py 只测了"静止 10 分钟"，两台相机都不掉；
  而历史上每次掉线都发生在机械臂运动时（腕部相机的线跟着手腕转）。
- 这个脚本把"运动"这个变量加回来，且不跑策略，所以：
    * 不依赖图像是否正确（换过插头也没关系）
    * 不会乱抓、不会撞桌子
- 掉线事件由 robust_io.CameraLink 打印：
    [cam:wrist] link lost (...) ; reopening ...
    [cam:wrist] recovered after 12.3s (reconnects=1)
  看哪一台在报，就知道问题跟着谁走。

用法
    python cam_stress.py --minutes 10
    python cam_stress.py --minutes 10 --scale 0.5     # 幅度减半
"""

import argparse
import time
from pathlib import Path

import sys

import cv2
import numpy as np

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from robust_io import CameraLink, read_pose_bus, send_goal

CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"

# 每个关节的扫动幅度(度)和频率(Hz)，相位错开，看起来像在做动作
SWEEP = {
    "shoulder_pan.pos": (20.0, 0.10, 0.0),
    "shoulder_lift.pos": (8.0, 0.07, 1.1),
    "elbow_flex.pos": (12.0, 0.13, 2.0),
    "wrist_flex.pos": (15.0, 0.15, 0.6),
    "wrist_roll.pos": (30.0, 0.20, 0.0),   # 最主要的线缆弯折来源
}


CAMS = {"overhead": "/dev/so101_overhead", "wrist": "/dev/so101_wrist"}


def probe(path, frames=3):
    """能开、能出图才算可用。"""
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        cap.release()
        return False, "open failed"
    for _ in range(frames):
        ok, fr = cap.read()
        if not ok or fr is None:
            cap.release()
            return False, "read failed"
    cap.release()
    return True, "ok"


def preflight():
    """连机械臂之前先把相机检查清楚，别让 traceback 把人绕晕。"""
    bad = []
    for name, path in CAMS.items():
        ok, why = probe(path)
        print(f"  {name:9s} {path:22s} {why}", flush=True)
        if not ok:
            bad.append(name)
    if not bad:
        return True

    print("", flush=True)
    print("!! 相机不可用: " + ", ".join(bad), flush=True)
    print("   最常见原因: 插拔过 USB 之后没有重新跑 Start ——", flush=True)
    print("   相机的 /dev/so101_* 名字是 Start 时按挂载顺序建的，插头一动就得重建。", flush=True)
    print("   处理: 双击桌面 SO101-Start.cmd，然后重跑本脚本。", flush=True)
    print("   自查: ls -l /dev/so101_* ; ls /dev/video*", flush=True)
    print("        'usbipd list' 里对应 busid 应为 Attached（4-1 顶部 / 4-3 腕部）", flush=True)
    return False


def build_robot(fps):
    return SO101Follower(SO101FollowerConfig(
        port="/dev/so101_follower", id="so_follower", calibration_dir=Path(CALIB),
        cameras={
            "overhead": OpenCVCameraConfig(index_or_path="/dev/so101_overhead", fps=int(fps),
                                           width=640, height=480, color_mode=ColorMode.RGB,
                                           fourcc="MJPG"),
            "wrist": OpenCVCameraConfig(index_or_path="/dev/so101_wrist", fps=int(fps),
                                        width=640, height=480, color_mode=ColorMode.RGB,
                                        fourcc="MJPG"),
        }))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--scale", type=float, default=1.0, help="扫动幅度缩放")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--park_seconds", type=float, default=3.0)
    args = ap.parse_args()

    print("camera preflight:", flush=True)
    if not preflight():
        sys.exit(2)

    robot = build_robot(args.hz)
    robot.connect()
    names = [f"{m}.pos" for m in robot.bus.motors]

    links = {
        "overhead": CameraLink("overhead", robot.cameras["overhead"], grace_s=1.0, timeout_s=180),
        "wrist": CameraLink("wrist", robot.cameras["wrist"], grace_s=1.0, timeout_s=180),
    }

    start = read_pose_bus(robot, names)
    print("start pose:", np.round(start, 1), flush=True)
    print(f"sweeping {args.minutes:.0f} min, scale={args.scale}, hz={args.hz}", flush=True)

    idx = {n: i for i, n in enumerate(names)}
    amp = np.zeros(len(names), dtype=np.float32)
    for k, (a, f, ph) in SWEEP.items():
        if k in idx:
            amp[idx[k]] = a * args.scale

    dt = 1.0 / args.hz
    t0 = time.perf_counter()
    deadline = t0 + args.minutes * 60
    tick = 0
    cam_err = {"overhead": 0, "wrist": 0}

    try:
        while time.perf_counter() < deadline:
            t = time.perf_counter() - t0
            target = start.copy()
            for k, (a, f, ph) in SWEEP.items():
                if k in idx:
                    target[idx[k]] = start[idx[k]] + a * args.scale * np.sin(2 * np.pi * f * t + ph)
            send_goal(robot, {names[j]: float(target[j]) for j in range(len(names))})

            for cam, link in links.items():
                try:
                    link.read()
                except Exception as exc:
                    cam_err[cam] += 1
                    print(f"[stress] {cam} read gave up: {exc}", flush=True)

            tick += 1
            if tick % int(args.hz * 5) == 0:
                el = time.perf_counter() - t0
                print(f"[stress] {el:6.1f}s tick {tick:6d} "
                      f"reconnects overhead={links['overhead'].reconnects} "
                      f"wrist={links['wrist'].reconnects} "
                      f"errors overhead={cam_err['overhead']} wrist={cam_err['wrist']}",
                      flush=True)

            rest = t0 + tick * dt - time.perf_counter()
            if rest > 0:
                time.sleep(rest)
    finally:
        print("returning to start pose ...", flush=True)
        cur = read_pose_bus(robot, names)
        n = max(1, int(args.park_seconds * 60))
        for i in range(1, n + 1):
            p = cur + (start - cur) * (i / n)
            send_goal(robot, {names[j]: float(p[j]) for j in range(len(names))})
            time.sleep(1.0 / 60)
        print("done. reconnects: overhead=%d wrist=%d  errors: overhead=%d wrist=%d"
              % (links["overhead"].reconnects, links["wrist"].reconnects,
                 cam_err["overhead"], cam_err["wrist"]), flush=True)
        try:
            robot.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
