#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""
world_check.py -- compare dataset joint targets against the real world seen by the camera.

replay_diff.py proved the follower executes the dataset frames faithfully (<2 deg), but
both sides used the SAME calibration, so that test is blind to calibration drift
(self-consistent but possibly globally shifted).

This script checks a different coordinate system: images.
  1. put the follower at pose of dataset frame k
  2. grab a live overhead frame
  3. pull the recorded frame k straight out of the dataset video (ffmpeg)
  4. save side-by-side + red/green overlay; overlap = aligned, ghosting = shift

usage:
  python world_check.py --episode 1
  python world_check.py --episode 1 --frames 0,60,120
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = "/home/overlume/so101/so101-act-real/datasets/grab-orange-cube-v1"
REPO = "overlume/grab-orange-cube-v1"
CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower/so_follower.json"
CAM = "/dev/so101_overhead"


def build(episode, root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(REPO, root=root)
    names = [str(n) for n in ds.meta.features["action"]["names"]]
    try:
        start = int(ds.meta.episodes[episode]["dataset_from_index"])
        stop = int(ds.meta.episodes[episode]["dataset_to_index"])
    except AttributeError:
        start = int(ds.episode_data_index["from"][episode])
        stop = int(ds.episode_data_index["to"][episode])

    files = sorted((Path(root) / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = df.sort_values("index").reset_index(drop=True)
    ep = df.iloc[start:stop].reset_index(drop=True)
    return names, ep


def episode_meta(root, episode):
    eps = pd.read_parquet(sorted((Path(root) / "meta" / "episodes").rglob("*.parquet"))[0])
    row = eps.iloc[episode]
    out = {}
    for cam in ("overhead", "wrist"):
        out[cam] = {
            "chunk": int(row[f"videos/observation.images.{cam}/chunk_index"]),
            "file": int(row[f"videos/observation.images.{cam}/file_index"]),
            "from": float(row[f"videos/observation.images.{cam}/from_timestamp"]),
        }
    return out


def grab_video(path, t):
    """Decode one frame at t seconds with ffmpeg (cv2 cannot seek this AV1 file)."""
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path),
        "-frames:v", "1", "-f", "image2", "-vcodec", "png", "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0 or not p.stdout:
        return None
    buf = np.frombuffer(p.stdout, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_live(cam, tries=4):
    for i in range(tries):
        try:
            f = cam.read()
            if hasattr(f, "numpy"):
                f = f.numpy()
            f = np.asarray(f)
            if f.dtype != np.uint8:
                f = f.astype(np.uint8)
            if f.size and f.max() > 10:
                return f
        except Exception as e:
            print(f"    cam read error: {e}")
            try:
                cam.disconnect()
                cam.connect()
            except Exception as e2:
                print(f"    cam reconnect failed: {e2}")
            time.sleep(0.5)
    return None


def main():
    global REPO
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--repo_id", default=REPO)
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--calib", default=CALIB)
    ap.add_argument("--camera", default=CAM)
    ap.add_argument("--port", default="/dev/so101_follower")
    ap.add_argument("--id", default="so_follower")
    ap.add_argument("--frames", default=None, help="comma separated frame indices")
    ap.add_argument("--settle", type=float, default=1.2)
    args = ap.parse_args()
    REPO = args.repo_id

    names, ep = build(args.episode, args.root)
    n = len(ep)
    meta = episode_meta(args.root, args.episode)
    acts = np.stack(ep["action"].values).astype(float)

    if args.frames:
        frames = [int(x) for x in args.frames.split(",")]
    else:
        frames = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    frames = [min(max(f, 0), n - 1) for f in frames]

    video = (
        Path(args.root)
        / "videos"
        / "observation.images.overhead"
        / f"chunk-{meta['overhead']['chunk']:03d}"
        / f"file-{meta['overhead']['file']:03d}.mp4"
    )

    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(
        SO101FollowerConfig(port=args.port, id=args.id, calibration_dir=Path(args.calib).parent)
    )
    cam = OpenCVCamera(
        OpenCVCameraConfig(
            index_or_path=Path(args.camera), fps=30, width=640, height=480, fourcc="MJPG"
        )
    )

    robot.connect()
    cam.connect()
    for _ in range(5):
        cam.read()
    print(f"episode {args.episode}: {n} frames; poses {frames}")
    print("3 秒后开始(只做定位, 不连续运动), 现在请把手拿开...")
    time.sleep(3)
    try:
        for k in frames:
            t = meta["overhead"]["from"] + float(ep["timestamp"].iloc[k])
            rec = grab_video(video, t)
            action = {name: float(v) for name, v in zip(names, acts[k])}
            robot.send_action(action)
            time.sleep(args.settle)
            live = read_live(cam)
            if live is None:
                print(f"  frame {k}: camera read failed")
                continue
            if rec is None:
                print(f"  frame {k}: video decode failed (t={t:.2f}s)")
                continue
            print(f"    live min={live.min()} max={live.max()} mean={live.mean():.1f}")
            if rec.shape != live.shape:
                rec = cv2.resize(rec, (live.shape[1], live.shape[0]))
            ov = np.dstack([rec[:, :, 0], live[:, :, 1], np.zeros_like(rec[:, :, 0])])
            d = np.abs(rec.astype(np.int16) - live.astype(np.int16)).mean(axis=2)
            heat = cv2.applyColorMap(np.clip(d, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            out = np.vstack([np.hstack([rec, live]), np.hstack([ov, heat])])
            print(f"  frame {k}: mean|diff|={d.mean():.1f}")
            name = f"world_ep{args.episode}_f{k:04d}.png"
            cv2.imwrite(name, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            print(f"  frame {k}: t={t:.2f}s -> {name}")
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        cam.disconnect()
        robot.disconnect()
    print()
    print("看 world_ep*.png: 上排 左=数据集视频 右=刚拍的; 下排 红=录制 绿=实时")
    print("  红绿重合成灰/白 -> 世界位姿一致")
    print("  明显红绿分离   -> 世界位姿偏了")


if __name__ == "__main__":
    main()