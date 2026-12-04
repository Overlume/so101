#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""pad_align.py — 黑垫对位工具

用途：把 overhead 相机调回「训练时的视角」。
参照值来自前 101 条示范（每集中间帧）黑垫圆心的中位位置：
    圆心 (312.3, 334.8)   视半径 27.1 px
黑垫是桌上的刚体参照物，它回到原位，就说明相机回到了训练时的视角。

用法：
    python pad_align.py                  # 测一次，打印偏差并存图
    python pad_align.py --watch          # 每秒刷新，边拧相机边看
    python pad_align.py --ref 312.3,334.8,27.1
    python pad_align.py --tol 4          # 对位判定容差(px)
    python pad_align.py --imshow         # 弹窗显示（WSLg 可用时）

输出：scene_checks/pad_align.png
"""
import argparse
import pathlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DEV = "/dev/so101_overhead"
HERE = Path("./")
OUT_DIR = HERE / "scene_checks"
REF_DEFAULT = (312.3, 334.8, 27.1)
PX_X, PX_Y = 13.3, 8.0          # px/cm，粗估（横向较准，纵向受俯角压缩）
AREA_MIN, AREA_MAX = 600, 5000


def _open(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    return cap if cap.isOpened() else None


def grab(dev=DEV, w=640, h=480, fps=30, frames=8):
    cap = None
    for attempt in range(3):                      # 刚上电/USB 刚挂载时首次 open 常失败
        cap = _open(dev)
        if cap is not None:
            break
        time.sleep(0.5)
    if cap is None and dev.startswith("/dev/"):
        try:                                      # 兜底：按 videoN 的索引打开
            idx = int(pathlib.Path(dev).resolve().name.replace("video", ""))
            cap = _open(idx)
        except Exception:
            cap = None
    if cap is None:
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    fr = None
    for _ in range(frames):
        ok, f = cap.read()
        if ok:
            fr = f
    cap.release()
    return fr


def detect_pad(img):
    """返回 (x, y, r, area)；找不到返回 None。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best = None
    for vmax in (60, 75, 90):
        mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, vmax))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < AREA_MIN or a > AREA_MAX:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            circ = a / (np.pi * r * r + 1e-6)
            if circ < 0.65 or r < 20:
                continue
            score = circ * a
            if best is None or score > best[0]:
                best = (score, x, y, r, a)
        if best is not None:
            break
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def verdict(cur, ref, tol):
    cx, cy, cr = cur[:3]
    rx, ry, rr = ref
    dx, dy = rx - cx, ry - cy          # 画面里黑垫还需要移动的量
    dist = float(np.hypot(dx, dy))
    r_ratio = cr / rr if rr > 0 else 1.0
    ok = abs(dx) <= tol and abs(dy) <= tol
    return dict(dx=dx, dy=dy, dist=dist, r_ratio=r_ratio, ok=ok)


def describe(cur, ref, tol):
    cx, cy, cr = cur[:3]
    rx, ry, rr = ref
    v = verdict(cur, ref, tol)
    dx, dy = v["dx"], v["dy"]
    lines = []
    lines.append(f"黑垫实测 ({cx:6.1f}, {cy:6.1f})  r={cr:4.1f}   目标 ({rx:5.1f}, {ry:5.1f})  r={rr:4.1f}")
    lines.append(f"偏差   dx={-dx:+6.1f}px  dy={-dy:+6.1f}px   直线距离 {v['dist']:5.1f}px"
                 f"  (≈{abs(dx)/PX_X:.1f}cm 横向, {abs(dy)/PX_Y:.1f}cm 纵向)")
    if v["ok"]:
        lines.append("判定   ✅ 已对位")
        return "\n".join(lines)

    # 画面要移动  <->  相机要移动（方向相反）
    hx = ("右" if dx > 0 else "左") + f"{abs(dx):.0f}px"
    hy = ("下" if dy > 0 else "上") + f"{abs(dy):.0f}px"
    camx = ("左" if dx > 0 else "右") + f"{abs(dx)/PX_X:.1f}cm"
    camy = ("上" if dy > 0 else "下") + f"{abs(dy)/PX_Y:.1f}cm"
    lines.append(f"画面需要  黑垫往{hx}、{hy}")
    lines.append(f"相机需要  往{camx}、往{camy} 平移（画面动的方向与相机相反）")
    if v["r_ratio"] > 1.02:
        lines.append(f"另外   视半径比参考大 {(v['r_ratio']-1)*100:.0f}% → 相机偏近/偏低头，往后撤一点")
    elif v["r_ratio"] < 0.98:
        lines.append(f"另外   视半径比参考小 {(1-v['r_ratio'])*100:.0f}% → 相机偏远，往前推一点")
    return "\n".join(lines)


def render(img, cur, ref, tol):
    vis = img.copy()
    rx, ry, rr = ref
    cv2.drawMarker(vis, (int(round(rx)), int(round(ry))), (0, 220, 0),
                   cv2.MARKER_CROSS, 26, 2)
    cv2.circle(vis, (int(round(rx)), int(round(ry))), int(round(rr)), (0, 220, 0), 1)
    cv2.circle(vis, (int(round(rx)), int(round(ry))), int(round(tol)), (0, 160, 0), 1)
    if cur is not None:
        cx, cy, cr, _ = cur
        cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(cr)), (0, 0, 255), 2)
        cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), (0, 0, 255),
                       cv2.MARKER_CROSS, 18, 2)
        cv2.line(vis, (int(round(cx)), int(round(cy))), (int(round(rx)), int(round(ry))),
                 (0, 220, 255), 2)
        v = verdict(cur, ref, tol)
        cv2.putText(vis, f"dx={-v['dx']:+.0f} dy={-v['dy']:+.0f} d={v['dist']:.0f}px",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, "ALIGNED" if v["ok"] else "MOVE CAMERA",
                    (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 220, 0) if v["ok"] else (0, 60, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(vis, "PAD NOT FOUND", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, "green=target(312,335) r=27.1   red=current", (8, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return vis


def measure(ref, tol):
    img = grab()
    if img is None:
        print(f"打不开相机 {DEV}")
        return None, None, None
    cur = detect_pad(img)
    vis = render(img, cur, ref, tol)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "pad_align.png"
    cv2.imwrite(str(out), vis)
    if cur is None:
        print("未找到黑垫（被机械臂挡住？或者曝光变了）")
        print(f"图: {out}")
        return None, None, out
    print(describe(cur, ref, tol))
    print(f"图: {out}")
    return cur, vis, out


def main():
    ap = argparse.ArgumentParser(description="黑垫对位工具")
    ap.add_argument("--ref", default="312.3,334.8,27.1", help="目标 x,y,r（默认取前 101 条示范围的中位值）")
    ap.add_argument("--tol", type=float, default=4.0, help="对位容差 px（默认 4）")
    ap.add_argument("--watch", action="store_true", help="循环刷新，边调边看（Ctrl-C 退出）")
    ap.add_argument("--imshow", action="store_true", help="弹窗显示（需要 WSLg）")
    args = ap.parse_args()

    try:
        rx, ry, rr = (float(v) for v in args.ref.split(","))
    except Exception:
        rx, ry, rr = REF_DEFAULT
    ref = (rx, ry, rr)

    if not args.watch:
        measure(ref, args.tol)
        return 0

    print("每 1 秒刷新一次，Ctrl-C 退出。绿的十字是目标位置。")
    try:
        while True:
            img = grab(frames=5)
            if img is None:
                print("相机读取失败", file=sys.stderr)
                time.sleep(1)
                continue
            cur = detect_pad(img)
            vis = render(img, cur, ref, args.tol)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT_DIR / "pad_align.png"), vis)
            if cur is None:
                line = "黑垫未找到（可能被机械臂挡住）"
            else:
                v = verdict(cur, ref, args.tol)
                state = "✅已对位" if v["ok"] else (
                    ("左" if v["dx"] > 0 else "右") + f"{abs(v['dx']):.0f}px " +
                    ("下" if v["dy"] > 0 else "上") + f"{abs(v['dy']):.0f}px")
                line = (f"dx={-v['dx']:+6.1f} dy={-v['dy']:+6.1f} "
                        f"dist={v['dist']:5.1f}px r={cur[2]:4.1f}({v['r_ratio']:.2f}) {state}")
            sys.stdout.write("\r" + line.ljust(92))
            sys.stdout.flush()
            if args.imshow:
                cv2.imshow("pad_align", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
