#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""一边回放数据集的动作，一边抓 overhead 画面，事后和数据集视频逐帧并排。

这是判断"回放到底偏不偏"最直接的证据：手臂在动、相机在拍，
最后把同一帧号的「数据集视频帧」和「现场照片」拼在一起，肉眼 + 数字一起看。

用法
----
    python replay_track.py --episode 0
    python replay_track.py --episode 0 --every 3 --loop 1
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scene_overlap import dataset_frame, load_episodes

DATA_ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"
CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=DATA_ROOT)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--every", type=int, default=3, help="每隔几帧存一张现场图")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--port", default="/dev/so101_follower")
    ap.add_argument("--id", default="so_follower")
    ap.add_argument("--cam", default="/dev/so101_overhead")
    ap.add_argument("--out", default=".//track")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 数据集
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action"])
                    for f in files], ignore_index=True)
    df = df[df["episode_index"] == args.episode].sort_values("frame_index")
    acts = np.stack(df["action"].to_list())
    n = len(acts)
    print(f"ep{args.episode}: {n} 帧 ({n/args.fps:.1f}s)")

    # ---- 硬件
    from pathlib import Path as P
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    robot = SO101Follower(SO101FollowerConfig(
        port=args.port, id=args.id, calibration_dir=P(CALIB), cameras={}))
    robot.connect()
    cam = OpenCVCamera(OpenCVCameraConfig(
        index_or_path=args.cam, fps=int(args.fps), width=640, height=480,
        fourcc="MJPG"))
    cam.connect(warmup=True)
    # 丢掉启动阶段可能拿到的空/绿帧
    good = 0
    for _ in range(40):
        try:
            f = cam.read_latest()
            if f is not None and float(f.mean()) > 5:
                good += 1
        except Exception:
            pass
        time.sleep(0.02)
    print(f"相机预热：拿到 {good} 张有效帧")

    keys = [f"{j}.pos" for j in JOINTS]
    shapes = {}
    shots = {}
    dt = 1.0 / args.fps
    t0 = time.perf_counter()
    try:
        print("开始回放 + 抓图 ...")
        for k in range(n):
            robot.send_action({keys[j]: float(acts[k][j]) for j in range(6)})
            if k % args.every == 0:
                try:
                    fr = cam.read_latest()
                    # lerobot 相机给的是 RGB，cv2 存盘要 BGR
                    shots[k] = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR) if fr is not None else None
                    shapes[k] = [round(float(v), 1) for v in acts[k]]
                except Exception as exc:
                    print(f"  frame {k} 抓图失败: {exc}")
            # 按 30Hz 走
            target = t0 + (k + 1) * dt
            slack = target - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
        print(f"完成，用时 {time.perf_counter()-t0:.1f}s，抓到 {len(shots)} 张")
    finally:
        try:
            cam.disconnect()
        except Exception:
            pass
        try:
            robot.bus.disconnect(disable_torque=False)
        except Exception:
            pass

    # ---- 事后拼图
    eps = load_episodes(root)
    ep = eps[eps["episode_index"] == args.episode].iloc[0]
    cache = Path("/tmp/scene_overlap_cache")
    cache.mkdir(parents=True, exist_ok=True)

    made = []
    for k in sorted(shots):
        if shots[k] is None:
            continue
        try:
            ref = dataset_frame(root, ep, "overhead", k, cache)
        except Exception as exc:
            print(f"  frame {k} 取数据集帧失败: {exc}")
            continue
        live = shots[k]
        h, w = ref.shape[:2]
        if live.shape[:2] != (h, w):
            live = cv2.resize(live, (w, h))
        d = cv2.absdiff(ref, live)
        panel = np.hstack([ref, live])
        cv2.putText(panel, f"dataset f{k}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, f"live f{k}  mad={float(d.mean()/255):.3f}", (w + 8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        p = out / f"cmp_{args.episode}_{k:04d}.png"
        cv2.imwrite(str(p), panel)
        made.append((k, float(d.mean() / 255), str(p)))

    print("\n帧号   mean|diff|   拼图")
    for k, m, p in made:
        print(f"{k:5d}   {m:.3f}      {p}")
    if made:
        worst = max(made, key=lambda x: x[1])
        print(f"\n差异最大的帧: {worst[0]}  mad={worst[1]:.3f}  {worst[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
