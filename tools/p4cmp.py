import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""P4 对照组：把 --log_joints 抓到的轨迹和 ep47 的示范抓取位姿比。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "./")
import pose_compare as pc

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
CSVP = Path("./scene_checks/p4_joints.csv")
EP = 47
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]

d = pc.load_data(ROOT)
epd = pc.load_episodes(ROOT) if hasattr(pc, "load_episodes") else None
if epd is None:
    import scene_overlap as so
    epd = so.load_episodes(ROOT)
seg = d.loc[d["episode_index"] == EP].sort_values("frame_index")
st = np.vstack([np.asarray(v, dtype=float) for v in seg["observation.state"].to_numpy()])
act = np.vstack([np.asarray(v, dtype=float) for v in seg["action"].to_numpy()])
ph = pc.episode_phases(st)
print("phases:", ph)
k_close = int(ph[1]) if not isinstance(ph, dict) else int(ph["grasp"])
DEMO_S = st[k_close]
DEMO_A = act[k_close]
print(f"ep{EP} 段长 {len(seg)}  抓取帧 k={k_close}")
print("  示范 state :", np.round(DEMO_S, 1).tolist())
print("  示范 action:", np.round(DEMO_A, 1).tolist())

df = pd.read_csv(CSVP)
S = [f"state_{n}" for n in JOINTS]
C = [f"cmd_{n}" for n in JOINTS]
stt = df[S].to_numpy(float)
cm = df[C].to_numpy(float)
t = df["tick"].to_numpy(float) / 30.0
print(f"行数 {len(df)}  时长约 {len(df)/30:.1f}s")

dist = np.abs(cm - DEMO_S).max(axis=1)
best = int(np.argmin(dist))
print(f"\n指令最接近示范抓取位姿的一刻: t={t[best]:.1f}s  最大单关节偏差 {dist[best]:.1f}°")
print("  指令:", np.round(cm[best], 1).tolist())
print("  示范:", np.round(DEMO_S, 1).tolist())
print("  实际:", np.round(stt[best], 1).tolist())
print("  差  :", np.round(cm[best] - DEMO_S, 1).tolist())

print("\n|cmd-state| 最大:", np.round(np.abs(cm - stt).max(axis=0), 1).tolist())

line = [f"{t[k]:.0f}s:{dist[k]:.0f}°" for k in range(0, len(cm), 30)]
print("\n逐秒:", "  ".join(line))

kg = int(np.argmin(cm[:, 5]))
print(f"\n夹爪指令最小 {cm[kg,5]:.1f} @ t={t[kg]:.1f}s  与示范差 {dist[kg]:.1f}°")
print(f"  夹爪指令范围 {cm[:,5].min():.1f} ~ {cm[:,5].max():.1f}")
