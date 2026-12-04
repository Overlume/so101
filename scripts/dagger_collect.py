#!/usr/bin/env python
"""
dagger_collect.py — DAgger 干预采集（按键控制版）

交互：
  策略跑的时候，leader 臂**跟着 follower 一起动**（舵机位置控制，始终同姿态）。
  按 [空格]  → 进入手动：leader 舵机松开（可自由拖动），从臂跟着你的手走，这一段自动入库
  按 [→]     → 回到策略：leader 重新锁住跟随从臂，策略接着跑
  按 [q]/[Esc] → 退出（会先把从臂平滑送回起始位姿）

用法：
  python dagger_collect.py --duration 300
"""
import argparse
import os
import queue
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np
import torch

from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.cameras.configs import ColorMode
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from robust_io import CameraLink, read_pose_bus, send_goal

NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
         "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
CKPT_ROOT = "/home/overlume/so101/so101-act-real/models/act-output/act_v3/checkpoints"
DS_ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_dagger"
CALIB_R = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"
CALIB_L = "/home/overlume/.cache/huggingface/lerobot/calibration/teleoperators/so_leader"
TASK = "so101_grab_orange_cube_dagger"
CAMS = {"overhead": ("/dev/so101_overhead", 480, 640),
        "wrist": ("/dev/so101_wrist", 480, 640)}


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


class Keys(threading.Thread):
    """非阻塞读单键。只关心 空格 / → / q。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.fd = sys.stdin.fileno()
        self.ok = sys.stdin.isatty()

    def run(self):
        if not self.ok:
            return
        old = termios.tcgetattr(self.fd)
        try:
            tty.setcbreak(self.fd)
            while True:
                r, _, _ = select.select([self.fd], [], [], 0.05)
                if not r:
                    continue
                ch = os.read(self.fd, 8)
                if not ch:
                    break
                if ch.startswith(b"\x1b["):
                    if ch.endswith(b"C"):
                        self.q.put("right")
                    continue
                if ch == b" ":
                    self.q.put("space")
                elif ch in (b"q", b"\x1b"):
                    self.q.put("quit")
        except Exception:
            pass
        finally:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, old)
            except Exception:
                pass

    def get(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None


def load_policy(step):
    p = Path(CKPT_ROOT) / str(step) / "pretrained_model"
    if not p.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {p}")
    policy = ACTPolicy.from_pretrained(str(p))
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(p))
    say("policy", f"{p.parent.name} chunk={getattr(policy.config, 'chunk_size', None)}")
    return policy, pre, post


def trim_start(chunk, thresh, max_skip):
    if chunk.shape[0] <= 1:
        return 0
    d = np.abs(chunk - chunk[0]).max(axis=1)
    idx = np.where(d > thresh)[0]
    return int(min(idx[0], max_skip)) if idx.size else 0


def build_dataset(repo_id, root):
    feats = {
        "observation.state": {"dtype": "float32", "shape": [6], "names": list(NAMES)},
        "action": {"dtype": "float32", "shape": [6], "names": list(NAMES)},
    }
    for k, (_, h, w) in CAMS.items():
        feats[f"observation.images.{k}"] = {
            "dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"]}
    rp = Path(root)
    if (rp / "meta" / "info.json").exists():
        ds = LeRobotDataset.resume(repo_id=repo_id, root=str(rp), batch_encoding_size=1)
        say("data", f"追加到已有数据集 {repo_id}（已有 {ds.meta.total_episodes} 集）")
        return ds
    if rp.exists():
        import shutil
        shutil.rmtree(rp)
        say("data", f"清掉残留空目录 {rp}")
    ds = LeRobotDataset.create(repo_id=repo_id, fps=30, features=feats, root=root,
                               robot_type="so_follower", use_videos=True)
    say("data", f"新数据集 {repo_id} -> {root}")
    return ds


def park(robot, target, leader=None, lead_target=None, slew=6.0, steps=50, dt=1 / 30.0):
    """从臂平滑回 target；若给 leader 则主臂同步跟随（同样 slew 限速），两台一起复位。"""
    try:
        cur = read_pose_bus(robot, NAMES)
        lead_goal = read_pose_bus(leader, NAMES) if leader is not None else None
        ltgt = lead_target if lead_target is not None else target
        for i in range(1, steps + 1):
            g = cur + (target - cur) * (i / steps)
            send_goal(robot, {NAMES[j]: float(g[j]) for j in range(6)})
            if lead_goal is not None:
                lg = lead_goal + (ltgt - lead_goal) * (i / steps) if i > 1 else lead_goal
                lead_goal = np.clip(lg, lead_goal - slew, lead_goal + slew)
                try:
                    leader.bus.sync_write(
                        "Goal_Position",
                        {NAMES[j].removesuffix(".pos"): float(lead_goal[j]) for j in range(6)})
                except Exception:
                    pass
            time.sleep(dt)
        if leader is not None:
            for _ in range(25):
                leader.bus.sync_write(
                    "Goal_Position",
                    {NAMES[j].removesuffix(".pos"): float(ltgt[j]) for j in range(6)})
                time.sleep(dt)
        say("park", f"从臂已回到起始位姿 {np.round(target, 1).tolist()}")
        if leader is not None:
            time.sleep(0.2)
            lp = read_pose_bus(leader, NAMES)
            d = np.abs(lp - ltgt)
            say("park", f"主臂 residual={np.round(lp - ltgt, 1).tolist()} max={float(d.max()):.1f}deg"
                        + ("" if d.max() < 4 else "  (未完全到位，可加大 --slew_deg)"))
    except Exception as e:
        say("warn", f"回位失败: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=str, default="080000")
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--n_exec", type=int, default=30)
    ap.add_argument("--trim_pause", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--trim_thresh", type=float, default=2.0)
    ap.add_argument("--trim_max", type=int, default=60)
    ap.add_argument("--slew_deg", type=float, default=6.0)
    ap.add_argument("--mirror_leader", action=argparse.BooleanOptionalAction, default=True,
                    help="策略运行时让 leader 跟随 follower（同姿态）")
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--max_episodes", type=int, default=60)
    ap.add_argument("--repo_id", type=str, default="overlume/grab_orange_cube_dagger")
    ap.add_argument("--root", type=str, default=DS_ROOT)
    ap.add_argument("--print_every", type=int, default=120)
    ap.add_argument("--park_on_exit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--selftest_manual", action="store_true",
                    help="自测：2s 自动进手动、推主臂、5s 回策略，用于验证复位")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    policy, pre, post = load_policy(args.step)

    robot = SO101Follower(SO101FollowerConfig(
        port="/dev/so101_follower", id="so_follower", calibration_dir=Path(CALIB_R),
        cameras={k: OpenCVCameraConfig(index_or_path=v[0], fourcc="MJPG", fps=30,
                                       width=v[2], height=v[1], color_mode=ColorMode.RGB)
                 for k, v in CAMS.items()}))
    robot.connect()
    leader = SO101Leader(SO101LeaderConfig(
        port="/dev/so101_leader", id="so_leader", calibration_dir=Path(CALIB_L)))
    leader.connect()
    links = {k: CameraLink(k, cam) for k, cam in robot.cameras.items()}

    def grab(k):
        try:
            fr = robot.cameras[k].read_latest()
            if fr is not None:
                return fr
        except Exception:
            pass
        return links[k].read()

    cam_keys = list(robot.cameras.keys())
    ds = build_dataset(args.repo_id, args.root)

    keys = Keys()
    keys.start()

    dt = 1.0 / args.fps
    st0 = read_pose_bus(robot, NAMES)
    say("start", f"follower={np.round(st0, 1).tolist()}")
    say("keys", "空格=手动微调  →=回到策略  q=退出")

    mode = "run"                 # run | manual
    cam_fail = False
    chunk = None
    n_infer = n_tick = 0
    episodes = 0
    t_begin = time.perf_counter()
    offset = np.zeros(6, dtype=np.float32)
    n_frames = 0
    lead_goal = read_pose_bus(leader, NAMES)
    lead0 = lead_goal.copy()
    leader.enable_torque()
    sel = {"n": 0, "origin": None, "did_space": False, "did_right": False}

    def start_manual(state, lead_now):
        nonlocal mode, offset, n_frames, chunk
        offset = (state - lead_now).astype(np.float32)
        leader.disable_torque()
        mode, n_frames, chunk = "manual", 0, None
        say("manual", f">>> 手动模式（leader 已松开）offset={np.round(offset, 1).tolist()}")

    def back_to_policy(why=""):
        nonlocal mode, episodes, n_frames, chunk, lead_goal
        if n_frames >= args.min_frames:
            ds.save_episode()
            episodes += 1
            say("data", f"入库 episode {episodes - 1}，{n_frames} 帧 {why}")
        else:
            ds.clear_episode_buffer()
            say("data", f"丢弃 {n_frames} 帧（不足 {args.min_frames}）")
        lead_goal = read_pose_bus(leader, NAMES)
        leader.enable_torque()
        n_frames, mode, chunk = 0, "run", None
        say("run", ">>> 回到策略")

    try:
        while True:
            if time.perf_counter() - t_begin >= args.duration or episodes >= args.max_episodes:
                break
            n_tick += 1
            target = t_begin + n_tick * dt
            now = time.perf_counter()
            if now - target > 0.5:
                t_begin = now - n_tick * dt
                target = now
            elif now < target:
                time.sleep(target - now)

            ev = keys.get()
            if args.selftest_manual:
                tt = time.perf_counter() - t_begin
                if mode == "run" and tt > 2.0 and not sel["did_space"]:
                    ev, sel["did_space"] = "space", True
                elif mode == "manual" and tt > 5.0 and not sel["did_right"]:
                    ev, sel["did_right"] = "right", True
            if ev == "quit":
                say("stop", "退出键")
                break

            state = read_pose_bus(robot, NAMES)
            lead_now = read_pose_bus(leader, NAMES)

            if ev == "space" and mode == "run":
                start_manual(state, lead_now)
                continue
            if ev == "right" and mode == "manual":
                back_to_policy()
                continue

            if args.selftest_manual and mode == "manual":
                tt = time.perf_counter() - t_begin
                if 2.0 < tt <= 5.0:
                    if sel["origin"] is None:
                        sel["origin"] = lead_now.copy()
                    sel["n"] += 1
                    ramp = min(1.0, sel["n"] / 30.0)
                    gl = sel["origin"] + np.array([20.0, 15.0, 0, 0, 0, 0], dtype=np.float32) * ramp
                    try:
                        leader.enable_torque()
                        leader.bus.sync_write(
                            "Goal_Position",
                            {NAMES[j].removesuffix(".pos"): float(gl[j]) for j in range(6)})
                        time.sleep(0.02)
                        lead_now = read_pose_bus(leader, NAMES)
                    except Exception as e:
                        say("warn", f"selftest push: {e}")

            if mode == "manual":
                goal = (lead_now + offset).astype(np.float32)
                goal = np.clip(goal, state - args.slew_deg, state + args.slew_deg)
                send_goal(robot, {NAMES[i]: float(goal[i]) for i in range(6)})
                imgs, ok = {}, True
                for k in cam_keys:
                    try:
                        imgs[k] = grab(k)
                    except Exception as e:
                        ok = False
                        say("warn", f"{k} 读图失败: {e} -> 结束本段手动录制")
                        break
                if not ok:
                    cam_fail = True
                if ok:
                    frame = {"observation.state": state, "action": goal, "task": TASK}
                    for k, im in imgs.items():
                        frame[f"observation.images.{k}"] = np.ascontiguousarray(im)
                    ds.add_frame(frame)
                    n_frames += 1
                if cam_fail:
                    cam_fail = False
                    back_to_policy("(相机掉线)")
                    continue
                if n_tick % args.print_every == 0:
                    say("manual", f"{n_tick} 录制中 {n_frames} 帧")
                continue

            # ---- 策略模式 ----
            if args.mirror_leader:
                lead_goal = np.clip(state, lead_goal - args.slew_deg, lead_goal + args.slew_deg)
                try:
                    leader.bus.sync_write("Goal_Position",
                                          {NAMES[i].removesuffix(".pos"): float(lead_goal[i])
                                           for i in range(6)})
                except Exception:
                    pass

            step = n_tick % max(1, args.n_exec)
            if chunk is None or step == 0:
                batch = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
                for k in cam_keys:
                    try:
                        fr = grab(k)
                    except Exception as e:
                        say("warn", f"{k} 读图失败: {e} -> 停止（策略没相机不能跑）")
                        raise KeyboardInterrupt
                    im = torch.from_numpy(np.ascontiguousarray(fr)).float()
                    if float(im.max()) > 1.5:
                        im = im.div(255.0)
                    if im.shape[0] != 3:
                        im = im.permute(2, 0, 1)
                    batch[f"observation.images.{k}"] = im.unsqueeze(0)
                batch["task"] = [TASK]
                batch = pre(batch)
                with torch.no_grad():
                    out = post(policy.predict_action_chunk(batch))
                chunk = out[0].float().cpu().numpy()
                n_infer += 1

            s = 0
            if args.trim_pause and float(np.abs(chunk - chunk[0]).max()) >= 5.0:
                s = trim_start(chunk, args.trim_thresh, args.trim_max)
            k = min(s + (n_tick % max(1, args.n_exec)), chunk.shape[0] - 1)
            send_goal(robot, {NAMES[i]: float(chunk[k][i]) for i in range(6)})

            if n_tick % args.print_every == 0:
                say("tick", f"{n_tick} {n_tick / (now - t_begin + 1e-9):.1f}Hz infer={n_infer} "
                            f"ep={episodes} pan={state[0]:6.1f} lift={state[1]:7.1f} "
                            f"grip={state[5]:5.1f}")
    except KeyboardInterrupt:
        say("stop", "Ctrl-C")
    finally:
        if mode == "manual" and n_frames:
            try:
                back_to_policy("(收尾)")
            except Exception as e:
                say("warn", f"收尾入库失败: {e}")
        if args.park_on_exit:
            try:
                park(robot, st0, leader if args.mirror_leader else None, lead0, args.slew_deg)
            except Exception:
                pass
        for obj in (leader, robot):
            try:
                obj.disconnect()
            except Exception:
                pass
        say("done", f"ticks={n_tick} infer={n_infer} episodes={episodes}")


if __name__ == "__main__":
    main()
