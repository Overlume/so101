import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import pathlib
import cv2, time, sys

CAMS = {"overhead": "/dev/so101_overhead", "wrist": "/dev/so101_wrist"}

for name, path in CAMS.items():
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print(f"{name:9s} OPEN FAILED  {path}")
        continue
    got, bad, t0 = 0, 0, time.perf_counter()
    last = None
    for _ in range(60):
        ok, fr = cap.read()
        if ok and fr is not None:
            got += 1
            last = fr
        else:
            bad += 1
    dt = time.perf_counter() - t0
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cc = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"{name:9s} {path}  ok={got:2d}/60 bad={bad:2d}  {got/dt:5.1f} real fps  "
          f"{w}x{h} fourcc={cc}  -> scene_checks/preflight_{name}.png")
    if last is not None:
        outdir = pathlib.Path(__file__).resolve().parents[1] / "scene_checks"; outdir.mkdir(exist_ok=True)
        cv2.imwrite(str(outdir / f"preflight_{name}.png"), last)