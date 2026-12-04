# 腕部相机（4-2 / `/dev/so101_wrist`）掉线：定性与处置

## 一句话结论

掉的是 **usbip 直通链路**，不是 `/dev` 命名错乱，也不是供电崩溃：Windows 侧 usbipd 把 4-2
这台设备"松手"（干净关闭导出，日志记 `released device at 4-2`），WSL 里立刻
`vhci_hcd: connection closed` + `usb 1-2: USB disconnect`，设备消失 13~15 s，
`usbip-auto-attach` 守护进程随后把它重新挂回来（`Device attached` + `Found UVC`）。
真正让人难受的不是这 15 s，而是 **lerobot 的相机读线程死掉 + `park()` 读不到位姿**，
导致推理当场 ABORT、接着掉力瘫软。

## 证据（2026-10-29 当天）

- 只有 4-2 掉：Application 日志近 8 h——4-1 claim 2/release 1，**4-2 claim 6/release 5**，
  4-3 1/1，4-4 2/1。4-1（overhead，同型号同 hub 另一口）从不掉。
- 掉线形态：16:04:44 claim → 16:07:59 / 16:10:59 / 16:11:28 / 16:13:48 四次 release，
  16:14:25 之后稳定。空闲 12 min、单路 90 s、双路 120 s 连续采集都不掉。
- 内核日志里 **没有任何枚举/传输错误**（无 `-71`、无 reset、无 descriptor 失败），
  只有 `vhci_hcd: connection closed`（有序 FIN，非 RST）→ `USB disconnect` → 13~15 s
  后 `Device attached` + `uvcvideo Found UVC`，device number 递增。
  唯一一次 `connection reset by peer` 与 `uvcvideo: Non-zero status (-32)` 同时发生，
  属拆除时 URB 强制回收的噪音。
- 手动 `usbipd detach --busid 4-2` 复现出的内核日志与自发掉线**完全同构**（同样的
  `connection closed` + 15 s 后自动挂回），说明事件本质是"对端主动解除导出"。
- `usbip-auto-attach` 只看 `usbip port`、发现没挂上才 attach，**从不 detach**；
  三个守护进程 pid 12794/12825/12867 自 16:04 起从未重启，Windows 侧三个
  `usbipd attach --auto-attach` 客户端进程也一直没死。所以不是"守护进程自己掐的"。
- 一个可能的上游诱因：掉线前 `1-1` 曾处于 Linux USB 自动挂起（`power/control=auto`,
  `runtime_status=suspended`）。廉价 UVC 相机 resume 失败会整颗设备重置，走 usbip
  就是这样一条 "设备消失 → 导出被解除" 的路径。**已通过 udev 永久禁用自动挂起**。

## 已做的三处改动

1. **`robust_io.py`（新增）** —— camera 自愈层：
   - `CameraLink.read()`：先原地重试 1.5 s，判定链路丢失后 `disconnect()` / `connect()`
     反复重开，最多等 120 s；恢复后打印 `recovered after N s (reconnects=k)`。
   - `read_pose_bus()` / `send_goal()`：只走串口总线，不碰相机。
     （等价于 `robot.send_action`，因为 `max_relative_target=None`。）
   - `read_observation()`：`SOFollower.get_observation()` 的相机自愈版。

2. **`infer_act.py`（已打补丁，备份 `infer_act.py.bak-20261029`）**：
   - `read_pose()` 改走总线 → 相机坏了 `park()` 仍能把机械臂送回起点；
   - 主循环 `obs = robot.get_observation()` → `read_observation(robot, links)`；
   - `park()` 内 `robot.send_action` → `send_goal`（绕开 `is_connected` 对相机的检查）；
   - `finally` 里改用 `robot.bus.disconnect(disable_torque=True)`：相机坏掉时
     `robot.disconnect()` 会被 `is_connected` 拦下，扭矩反而一直留着。

3. **`/etc/udev/rules.d/97-so101-camera-nosuspend.rules`（新增）**：
   两台 1e45:0209 相机 `power/control=on`，禁止 USB 运行时自动挂起。

## 验证

- 破坏性测试：相机采集途中 `usbipd detach --busid 4-2`（模拟掉线），
  `CameraLink` 打出 `link lost ... reopening` → 连续 7 次重开失败（`VIDIOC_REQBUFS: errno=19`）
  → `recovered after 15.6s (reconnects=1)`，之后稳定 30 fps 跑到结束。
  **同一场景下未打补丁的版本会在第 11 次读失败时线程自杀，推理立即 ABORT。**

## 还没排除的

腕部相机是跟着机械臂动的那一路，线材/接头/供电仍可能造成设备自重置（这是唯一能
解释"随机、只在动的时候"的物理原因）。下次掉线时看见证日志即可判定：

- 见证脚本：`C:\Users\Geo\AppData\Local\Temp\so101_watch2.ps1`，日志
  `...\so101_witness.log`，每秒记录 `usbipd list` 的 4-x 行与 3240 端口 TCP 状态。
- 若掉线瞬间 `USB[4-2 ... ]` **从列表里消失** → 设备在 Windows 侧掉了（线/口/供电）。
- 若 4-2 仍显示 `Attached`、只是 TCP 连接重建 → 是 usbipd 服务侧的导出解除
  （目前自动挂起已禁用，若仍复现就往服务/驱动方向查）。

## 顺带发现

同一个 UVC 设备**不能被两个进程同时采流**：一边有 preview/监控脚本占着
`/dev/so101_wrist`，另一边 `OpenCVCamera.connect()` 会直接
`ConnectionError: Failed to open`。跑推理前先确认没有别的窗口在预览。

## 回滚

```bash
cd ./
cp infer_act.py.bak-20261029 infer_act.py          # 还原脚本
sudo rm -f /etc/udev/rules.d/97-so101-camera-nosuspend.rules && sudo udevadm control --reload-rules
```

## 追加：17:06 的第二次现场实测（见证脚本 + log.txt）

用户 17:06 跑 `infer_act.py`（`log.txt`），两分钟内 4-2 掉了两次：

| Windows 时间 | 事件 | 见证脚本同一秒看到 |
|---|---|---|
| 17:06:49 | released（EventId 2） | 4-2 **整行从 `usbipd list` 消失**，TCP 50956 → TimeWait |
| 17:06:57 | — | 4-2 以 `Shared` 重新出现（设备回到 Windows 总线） |
| 17:07:04 | claimed（EventId 1） | 4-2 `Attached` |
| 17:07:17 | released | 4-2 再次消失 |
| 17:07:31 | claimed | 4-2 `Attached` |

判读：**4-2 不是"被解除导出"，而是整台设备从 Windows 主机总线上掉了**（`usbipd list`
里连一行都没有），约 8 s 后才重新枚举成 `Shared`、再被 auto-attach 挂回 `Attached`。
WSL 侧同步看到 `uvcvideo 1-2:1.0: Non-zero status (-32)` 紧跟
`vhci_hcd: connection closed` / `connection reset by peer`，device number 14→15→16 连续重枚举。

时间相关性（关键）：16:34–17:06 共 32 分钟空闲、不采流，一次没掉；一开推理（两路采流 +
机械臂在动）就在两分钟内掉两次。→ **只在设备被实际使用时掉，不是 idle 问题。**

旁证：4-1（overhead）在 Windows 的实例 ID 带序列号 `CN02KX4NLG0004ABK00`，4-2（wrist）
没有序列号、实例 ID 是端口派生的 `6&319B12F8&0&2`（且一整天没变）。同型号两台，手腕这台
连 USB 描述符都读不全 → 指向线材/插头/供电的信号完整性问题。

### 同一份日志里的另一个坑：连接阶段的串口校验错

```
ConnectionError: Failed to enable torque after 1 tries on 'shoulder_pan' (motor ID 1): Checksum error.
terminate called without an active exception / Aborted (core dumped)
```
`--duration inf` 那次是在 `robot.connect()` 就炸了：单次串口帧校验错（Feetech 总线）直接
终止运行。已在 `infer_act.py` 里给连接加了 3 次重试（失败时 `bus.disconnect(disable_torque=False)`
保位、间隔 1 s），不再一次校验错就整场报废。

### 下一步物理排查（软件侧已到极限）

1. **对调机位**：把 wrist 相机插到 4-1、overhead 插到 4-2，重跑。掉线跟着"相机"走 → 相机/线材；
   跟着"端口"走 → 那个 USB 口或 hub 供电。
2. 一边采流一边轻碰 wrist 相机线与插头（尤其靠近相机那端），能复现就是接触问题。
3. 两台相机 + 机械臂串口现在挂在同一个 hub 上；机械臂一动就掉 → 优先怀疑该 hub 的供电，
   换带外部供电的 hub，或把相机直插笔记本。

---

## 2026-10-29 晚：改接线（wrist 4-2 → 4-3），主臂不接入

掉线复盘：4-2 这个口每次都表现为"整台设备从 Windows 总线消失"，且只在采流/推理时发生，
空闲 32 分钟不掉。既然推理阶段不用主臂，就把 wrist 相机挪到原主臂口 4-3。

Windows 侧拓扑（`Get-PnpDevice`，2026-10-29 17:45）：

| 端口 | 设备 | 实例 ID | 位置 |
| --- | --- | --- | --- |
| 4-1 | overhead | `USB\VID_1E45&PID_0209\CN02KX4NLG0004ABK00`（有序列号） | `Port_#0001.Hub_#0004` |
| 4-3 | wrist（搬过来的） | `USB\VID_1E45&PID_0209\6&319B12F8&0&3`（无序列号） | `Port_#0003`，父设备仍是 `USB\VID_35D6&PID_2510\5&2653b269&0&2` |
| 4-4 | follower 控制板 | `1a86:55d3` | — |

注意：**4-1/4-3 仍在同一个 USB 2.0 hub（35d6:2510）上**，换口换的是插座与端口电路，
没换 hub；如果掉线跟着走，就是这台相机/线材本身，不是端口。

`SO101-attach.ps1` 的改动（备份 `SO101-attach.ps1.bak-20261029`）：

- `-WristBusId` 默认 `4-2` → **`4-3`**；`-LeaderBusId` 默认 `4-3` → **`none`**。
- 新增 `Test-LeaderExpected`：`none` / `-` / `off` / 空 表示主臂不接入 ——
  "控制板少于 2 块"的提示只在需要主臂时出现，现在只要 1 块板；别名表里显示"主臂未接入"。
- 挂载顺序仍是 overhead(4-1) → wrist(4-3) → follower(4-4)，所以 vhci 端口固定
  `1-1 = overhead`、`1-2 = wrist`，`/etc/udev/rules.d/98-so101-cameras.rules` 的
  `KERNELS=="1-1"/"1-2"` 规则不用动。
- 每次 Start 额外把两台相机的 `power/control` 写成 `on`（禁止 USB autosuspend）。

顺带修掉一个静默失效：`97-so101-camera-nosuspend.rules` 里的
`ATTR{power/control}="on"` 在 WSL 里其实**写不进去**——
`udevadm test` 报 `Failed to write ATTR{.../power/control}, ignoring: Permission denied`，
所以 1-1 一直是 `auto`（会 suspend）。改成
`RUN+="/bin/sh -c 'echo on > /sys$env{DEVPATH}/power/control'"`，
用 `udevadm trigger --action=add` 实测生效（1-1/1-2 都变成 `control=on runtime=active`）。

回滚：`SO101-attach.ps1 -Action stop` 后，
`SO101-attach.ps1 -Action start -WristBusId 4-2 -LeaderBusId 4-3`，并把相机插回 4-2。
