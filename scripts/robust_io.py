"""稳健 IO：让推理在相机 usbip 掉线后自己重连，而不是整体 ABORT。

为什么需要它
- 掉线现场：usbip 传输层偶发 `vhci_hcd: connection closed`，1-2(腕部相机) 断开
  13~15s 后 usbip-auto-attach 会重新挂上，/dev/so101_wrist 也会被 udev 重建。
- 但 lerobot 的 OpenCVCamera 读线程连续失败 11 次就 raise 自杀，之后 read_latest
  永远抛 RuntimeError("read thread is not running") —— 现场表现就是推理瞬间 ABORT。
- 更糟的是 infer_act 的 park() 用 get_observation() 读位姿，那也要读相机；相机一坏
  park 直接放弃，接着 disconnect() 掉力，机械臂就在半空瘫软。

本模块提供
- CameraLink.read()      相机读失败 -> 主动 disconnect/connect 重开，最多等 timeout_s
- read_pose_bus()        只走串口总线读关节角，完全不碰相机
- send_goal()            只走总线写目标角（等价 robot.send_action，因为 max_relative_target=None）
- read_observation()     = SOFollower.get_observation() 的相机自愈版
"""
from __future__ import annotations

import time

import numpy as np


class CameraLink:
    """把一台 OpenCVCamera 包成“坏了会自己重开”的读卡器。"""

    def __init__(self, name: str, cam, grace_s: float = 1.5, timeout_s: float = 120.0):
        self.name = name
        self.cam = cam
        self.grace_s = grace_s          # 先原地重试这么久，容忍偶发 500ms 抖动
        self.timeout_s = timeout_s      # 超过这么久还没回来才判定失败
        self.reconnects = 0

    def read(self) -> np.ndarray:
        # 1) 原地重试：偶发超时不要拆设备
        last: Exception | None = None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < self.grace_s:
            try:
                return self.cam.read_latest()
            except Exception as exc:  # TimeoutError / RuntimeError
                last = exc
                time.sleep(0.15)

        # 2) 判定为链路掉线：重开设备，直到超时
        print(f"[cam:{self.name}] link lost ({type(last).__name__}: {last}); reopening ...", flush=True)
        hard = time.perf_counter()
        delay = 0.5
        while True:
            self._reopen_cycle()
            try:
                frame = self.cam.read_latest()
            except Exception as exc:
                last = exc
                if time.perf_counter() - hard > self.timeout_s:
                    raise RuntimeError(
                        f"camera {self.name} did not come back within {self.timeout_s:.0f}s "
                        f"({type(last).__name__}: {last})"
                    ) from last
                time.sleep(delay)
                delay = min(delay * 1.5, 3.0)
                continue
            self.reconnects += 1
            print(f"[cam:{self.name}] recovered after {time.perf_counter() - hard:.1f}s "
                  f"(reconnects={self.reconnects})", flush=True)
            return frame

    def _reopen_cycle(self) -> None:
        try:
            self.cam.disconnect()
        except Exception:
            pass
        time.sleep(0.2)
        try:
            self.cam.connect(warmup=True)
        except Exception as exc:
            print(f"[cam:{self.name}] reopen failed: {type(exc).__name__}: {exc}", flush=True)


def read_pose_bus(robot, names, num_retry: int = 3) -> np.ndarray:
    """只读总线关节角。names 允许是 'xxx.pos' 形式。相机坏了也能用。"""
    raw = robot.bus.sync_read("Present_Position", num_retry=num_retry)
    return np.array([float(raw[k.removesuffix(".pos")]) for k in names], dtype=np.float32)


def send_goal(robot, goal: dict) -> None:
    """只写总线目标角，绕过 robot.send_action 的 is_connected 检查（相机坏了会被它拦住）。"""
    robot.bus.sync_write(
        "Goal_Position", {k.removesuffix(".pos"): float(v) for k, v in goal.items()}
    )


def read_observation(robot, links: dict, num_retry: int = 3) -> dict:
    """SOFollower.get_observation() 的替身：位姿走总线，图像走自愈 CameraLink。"""
    raw = robot.bus.sync_read("Present_Position", num_retry=num_retry)
    obs = {f"{motor}.pos": float(val) for motor, val in raw.items()}
    for key, link in links.items():
        obs[key] = link.read()
    return obs
