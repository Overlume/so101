import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import time
from pathlib import Path

import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"
REST = [-9.0, -107.0, 96.4, -101.0, 11.0, 2.2]

robot = SO101Follower(SO101FollowerConfig(
    port="/dev/so101_follower", id="so_follower",
    calibration_dir=Path(CALIB), cameras={}))
robot.connect()
names = list(robot.action_features)
cur = np.array([float(robot.get_observation()[k]) for k in names], dtype=np.float32)
print("current:", np.round(cur, 1), flush=True)
tgt = np.array(REST, dtype=np.float32)
steps = 200
for i in range(1, steps + 1):
    a = i / steps
    p = cur + (tgt - cur) * a
    robot.send_action({names[j]: float(p[j]) for j in range(len(names))})
    time.sleep(0.015)
time.sleep(0.3)
end = np.array([float(robot.get_observation()[k]) for k in names], dtype=np.float32)
print("parked:", np.round(end, 1), flush=True)
robot.disconnect()
print("disconnected; torque stays on, arm holds rest pose. Power off to fully release.", flush=True)