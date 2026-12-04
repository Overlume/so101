import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""同时盯两台相机，记录每一次掉线和恢复的时刻。

用法:
    python cam_watch.py --minutes 10

每个相机会单独开一条线程, 不断 open -> read -> 掉线 -> 重开, 只打印"事件",
不打印正常帧。跑完给一份汇总: 每台相机掉了几次、每次断了多久。

判读方式(做相机对调实验时):
    掉线事件出现在哪个名字上, 就说明问题跟着谁走。
"""

import argparse
import threading
import time

import cv2

CAMS = {
    "overhead": "/dev/so101_overhead",
    "wrist": "/dev/so101_wrist",
}


def open_cam(path, tries=1):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def watch(name, path, deadline, stats, lock):
    events = []          # (kind, t, extra)
    frames = 0
    drops = 0
    cap = None
    last_ok = None

    def log(kind, msg):
        events.append((kind, time.time(), msg))
        print(f"[{time.strftime('%H:%M:%S')}] {name:9s} {msg}", flush=True)

    while time.time() < deadline:
        if cap is None:
            cap = open_cam(path)
            if cap is None:
                if last_ok is not None or drops == 0:
                    log("down", f"open failed  {path}")
                time.sleep(0.25)
                continue
            if drops > 0 or last_ok is not None:
                log("up", f"reopened  {path}")
            last_ok = time.time()

        ok, fr = cap.read()
        if ok and fr is not None:
            frames += 1
            last_ok = time.time()
            continue

        # 读失败: 关掉重来
        cap.release()
        cap = None
        drops += 1
        t_down = time.time()
        log("down", "read failed -> reopening ...")

        # 等它回来, 记录断了多久
        t0 = time.time()
        while time.time() < deadline:
            time.sleep(0.25)
            c = open_cam(path)
            if c is not None:
                cap = c
                log("up", f"recovered after {time.time() - t_down:.1f}s")
                break
        if cap is None:
            log("down", f"NOT recovered within {time.time() - t0:.0f}s")

    if cap is not None:
        cap.release()

    with lock:
        stats[name] = {"frames": frames, "drops": drops, "events": events}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    args = ap.parse_args()

    deadline = time.time() + args.minutes * 60
    print(f"watching both cameras for {args.minutes:.0f} min ...", flush=True)

    stats, lock = {}, threading.Lock()
    threads = [
        threading.Thread(target=watch, args=(n, p, deadline, stats, lock), daemon=True)
        for n, p in CAMS.items()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print("\n===== summary =====")
    for n, p in CAMS.items():
        s = stats.get(n, {"frames": 0, "drops": 0, "events": []})
        fps = s["frames"] / (args.minutes * 60)
        print(f"{n:9s} {p:22s} drops={s['drops']}  frames={s['frames']}  avg={fps:.1f} fps")
        for kind, t, msg in s["events"]:
            print(f"    {time.strftime('%H:%M:%S', time.localtime(t))}  {kind:4s}  {msg}")


if __name__ == "__main__":
    main()
