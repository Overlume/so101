import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""网格搜索几何校正（旋转/缩放 + 相位相关平移），看几何差能解释多少 SSIM 差距。"""
import cv2
import numpy as np
from pathlib import Path

import scene_overlap as so

SC = Path("./scene_checks")
ref = cv2.imread(str(SC / "wrist_cam_check_ref.png"))
live = cv2.imread(str(SC / "wrist_cam_check_live.png"))
h, w = ref.shape[:2]
gref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
win = cv2.createHanningWindow((w, h), cv2.CV_32F)
mask = np.zeros((h, w), np.uint8)
mask[int(h * 0.10):int(h * 0.90), int(w * 0.10):int(w * 0.90)] = 255


def score(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ma, mb = ga[mask > 0], gb[mask > 0]
    ma = (ma - ma.mean()) / (ma.std() + 1e-6)
    mb = (mb - mb.mean()) / (mb.std() + 1e-6)
    # 结构相似：归一化互相关（对亮度/增益不敏感）
    return float((ma * mb).mean())


base = score(ref, live)
print("未校正 运行 NCC = %.3f" % base)

best = (-1, None)
for ang in np.arange(-12, 12.01, 1.0):
    for sc in np.arange(0.90, 1.1001, 0.02):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        t = cv2.warpAffine(live, M, (w, h))
        gt = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(gref, gt, win)
        M2 = np.float32([[1, 0, dx], [0, 1, dy]])
        t2 = cv2.warpAffine(t, M2, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        v = score(ref, t2)
        if v > best[0]:
            best = (v, (ang, sc, dx, dy))

v, (ang, sc, dx, dy) = best
print("最佳几何校正: 旋转 %+.0f deg  缩放 %.2f  平移 (%+.1f, %+.1f)  NCC = %.3f"
      % (ang, sc, dx, dy, v))

M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
t = cv2.warpAffine(live, M, (w, h))
t = cv2.warpAffine(t, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
print("  SSIM(原始) %.3f -> SSIM(几何校正后) %.3f   hsv_corr %.3f -> %.3f"
      % (so.ssim(ref, live), so.ssim(ref, t), so.hsv_corr(ref, live), so.hsv_corr(ref, t)))


def color_transfer(src, dst):
    out = src.astype(np.float32)
    for c in range(3):
        sm, ss = out[:, :, c].mean(), out[:, :, c].std() + 1e-6
        dm, ds = dst[:, :, c].astype(np.float32).mean(), dst[:, :, c].astype(np.float32).std()
        out[:, :, c] = (out[:, :, c] - sm) / ss * ds + dm
    return np.clip(out, 0, 255).astype(np.uint8)


tc = color_transfer(t, ref)
print("  +颜色归一后 SSIM %.3f  hsv_corr %.3f" % (so.ssim(ref, tc), so.hsv_corr(ref, tc)))
print("  自比基线 SSIM 0.959（同位姿噪声地板）")

panel = np.hstack([ref, live, t, tc])
panel = cv2.resize(panel, None, fx=0.55, fy=0.55)
cv2.putText(panel, "train | live | geo-corrected | +color", (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(str(SC / "wrist_cam_check_aligned.png"), panel)
print("  figure:", SC / "wrist_cam_check_aligned.png")
