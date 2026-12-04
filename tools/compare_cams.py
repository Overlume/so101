#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""对比「旧相机拍的照片」和「新相机拍的照片」：色偏、曝光、几何、黑点尺度。

用法:
    python compare_cams.py                      # 用 scene_checks/live_*.png 当旧图
    python compare_cams.py old_overhead.png      # 指定旧图（只比 overhead）

输出: scene_checks/cam_compare_<cam>.png + 终端表格
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SC = HERE.parent / "scene_checks"
DESK = (60, 300, 340, 460)          # x0,y0,x1,y1 —— 左下桌面，避开机械臂
PAD_MIN_AREA, PAD_MAX_AREA = 400, 4000


def black_pad(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[:, :, 2] < 70).astype(np.uint8) * 255
    m[: int(img.shape[0] * 0.55), :] = 0
    n, _, stats, cents = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if PAD_MIN_AREA <= a <= PAD_MAX_AREA and 0.6 < w / max(h, 1) < 1.7 and w > 18:
            if best is None or a > best[0]:
                best = (a, cents[i], w, h)
    if best is None:
        return None
    a, c, w, h = best
    return dict(c=(c[0], c[1]), area=a, r=float(np.sqrt(a / np.pi)))


def desk_stats(img):
    x0, y0, x1, y1 = DESK
    roi = img[y0:min(y1, img.shape[0]), x0:min(x1, img.shape[1])]
    f = roi.astype(np.float32)
    b, g, r = f.reshape(-1, 3).mean(axis=0)
    h = cv2.calcHist([roi], [0, 1], None, [8, 8], [0, 180, 0, 256])
    return dict(b=float(b), g=float(g), r=float(r),
                gray=float(0.114 * b + 0.587 * g + 0.299 * r),
                std=float(f.mean(axis=2).std()),
                hsv=cv2.normalize(h, None).astype(np.float32))


def align(old, new):
    """用桌面纹理估计新图相对旧图的平移/旋转。"""
    x0, y0, x1, y1 = DESK
    o = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY).astype(np.float32)[y0:y1, x0:x1] / 255.0
    n = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY).astype(np.float32)[y0:y1, x0:x1] / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6)
    try:
        score, warp = cv2.findTransformECC(o, n, warp, cv2.MOTION_EUCLIDEAN, crit, None, 5)
    except cv2.error as e:
        return None, None, str(e).strip().split("\n")[-1]
    return float(score), warp, None


def compare(cam, old_path, new_path):
    old = cv2.imread(str(old_path))
    new = cv2.imread(str(new_path))
    if old is None or new is None:
        print(f"[{cam}] 读不到图: {old_path} / {new_path}")
        return None
    print(f"\n=== {cam} ===")
    print(f"  旧图 {old_path.name} {old.shape[1]}x{old.shape[0]}")
    print(f"  新图 {new_path.name} {new.shape[1]}x{new.shape[0]}")
    if old.shape != new.shape:
        new = cv2.resize(new, (old.shape[1], old.shape[0]))

    so, sn = desk_stats(old), desk_stats(new)
    print("  桌面区域 (避开机械臂):")
    for k in ("b", "g", "r", "gray", "std"):
        print(f"    {k:5s} 旧 {so[k]:6.1f}  新 {sn[k]:6.1f}  差 {sn[k]-so[k]:+6.1f}")
    gains = [sn[k] / max(so[k], 1e-6) for k in ("b", "g", "r")]
    print(f"    通道增益 (新/旧) R:{gains[2]:.3f} G:{gains[1]:.3f} B:{gains[0]:.3f}")
    corr = float(cv2.compareHist(so["hsv"], sn["hsv"], cv2.HISTCMP_CORREL))
    print(f"    桌面 HSV 直方图相关: {corr:.3f}  (1=一致, <0.9 就有明显色偏)")

    po, pn = black_pad(old), black_pad(new)
    print("  黑垫:")
    for tag, p in (("旧", po), ("新", pn)):
        if p is None:
            print(f"    {tag}: 未检出")
        else:
            print(f"    {tag}: 中心 ({p['c'][0]:.1f},{p['c'][1]:.1f})  "
                  f"面积 {p['area']:5d}  r={p['r']:.1f}px")
    if po and pn:
        d = np.hypot(pn['c'][0] - po['c'][0], pn['c'][1] - po['c'][1])
        print(f"    位移 {d:.1f}px   r 比 {pn['r']/po['r']:.3f} "
              f"(偏离 1 说明焦距/高度变了 {abs(pn['r']/po['r']-1)*100:.1f}%)")

    score, warp, err = align(old, new)
    if warp is not None:
        dx, dy = warp[0, 2], warp[1, 2]
        rot = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
        print(f"  桌面纹理对齐: dx={dx:+.1f}px dy={dy:+.1f}px rot={rot:+.2f}° "
              f"ECC={score:.3f}")
        print("    (|dx|,|dy|<3px 且 |rot|<0.3° -> 视角没变；超出就是相机位置/焦距动了)")
    else:
        print(f"  桌面纹理对齐失败: {err}")

    x0, y0, x1, y1 = DESK
    diff = np.abs(old.astype(np.int16) - new.astype(np.int16))
    mad_desk = float(diff[y0:y1, x0:x1].mean()) / 255.0
    mad_all = float(diff.mean()) / 255.0
    print(f"  像素差: 桌面 {mad_desk:.3f}  全图 {mad_all:.3f}")

    panel = np.hstack([old, new])
    heat = cv2.applyColorMap(cv2.convertScaleAbs(diff.mean(axis=2) * 2), cv2.COLORMAP_JET)
    out = np.vstack([panel, np.hstack([heat, np.zeros_like(heat)])])
    cv2.putText(out, f"{cam}  OLD | NEW | |diff|", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    p = SC / f"cam_compare_{cam}.png"
    cv2.imwrite(str(p), out)
    print(f"  对比图: {p}")
    return dict(cam=cam, desk_old=so, desk_new=sn, corr=corr,
                pad_old=po, pad_new=pn,
                ecc=(None if warp is None else (dx, dy, rot, score)),
                mad_desk=mad_desk, mad_all=mad_all)


def main():
    old_overhead = SC / "live_overhead.png"
    old_wrist = SC / "live_wrist.png"
    args = sys.argv[1:]
    if len(args) >= 2:
        pairs = [("overhead", Path(args[0]), Path(args[1]))]
    else:
        pairs = [("overhead", old_overhead, HERE / "preflight_overhead.png"),
                 ("wrist", old_wrist, HERE / "preflight_wrist.png")]
    for cam, o, n in pairs:
        if not o.exists():
            print(f"[{cam}] 旧图不存在: {o}")
            continue
        if not n.exists():
            print(f"[{cam}] 新图不存在: {n}")
            continue
        compare(cam, o, n)


if __name__ == "__main__":
    main()
