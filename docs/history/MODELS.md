# 模型目录约定

> **最后更正：2026-11-16（第二轮整理）**。本文档原先停在 act_v3，且把不存在的 `act_smoke` 当成现存产物；现已按磁盘实况（`models/act-output/`）与代码默认值逐项更正。旧记载与更正的对照见文末 `5。
> 业务层的模型结论（哪一代最好、为什么退化）以 `PROJECT_STATUS.md` `3 为准；本文件只讲**目录约定与默认值**。

## 1. 目录结构

所有 ACT 训练产物统一放在（项目根之外，只读引用）：

```
/home/overlume/so101/so101-act-real/models/act-output/<run_name>/
    checkpoints/
        002500/
            pretrained_model/     # 推理用（--policy.path 指这里）
            training_state/       # 训练状态（resume 用）
        005000/
        ...
        last -> 002500            # 指向最新数字步数的符号链接
    <run_name>.log                # 训练日志（与 run 目录同级，不放进 run 里）
```

两条硬约定：

1. **不要用 `last` 作为部署/评测路径**（符号链接会导致日志与实际步数对不上），一律写六位数字步数。
2. **`--output_dir` 必须是不存在的目录**（lerobot 要求），全新 run 不能 resume 到已有目录。

## 2. 当前磁盘内容（2026-11-16 实测）

| run | 起始 | 训练数据 | 存档步数 | 每步 | 合计 | 日志 | 状态 |
|---|---|---|---|---|---|---|---|
| `act_v2` | from scratch | v2（129 集，**数据集已删除**） | 070000–100000（4） | 593 MB | 2373.97 MB | 无 | 仅历史/回退 |
| `act_v3` | from scratch | v3（144 集） | 010000–080000（8） | 592 MB | 4732.63 MB | 无 | 旧腕部相机下最好一代 |
| `act_v4` | act_v3/080000 | v3 + dagger | 005000–020000（4） | 591 MB | 2363.45 MB | `act_v4.log` 1.40 MB | 新相机首次训练，已退化 |
| `act_v5` | act_v3/080000 | v3b（164 集） | 002500–010000（4） | 591 MB | 2363.45 MB | `act_v5.log` 0.27 MB | **当前默认 002500** |

- `models/act-output/` 合计 11835.17 MB（约 11.56 G）。
- 每个数字步数目录下只有 `pretrained_model/` 与 `training_state/` 两个子目录。
- 换模型：`--ckpt_root <run>/checkpoints --step <六位步数>`，不改代码。

## 3. 代码里的默认值（2026-11-16 逐行核对）

| 位置 | 当前值 | 备注 |
|---|---|---|
| `infer_act.py:20-21` | `act_v5/checkpoints` + `DEFAULT_STEP="002500"` | 部署默认 |
| `eval_bench.py:51` | `act_v5/checkpoints` | 评测默认根目录 |
| `eval_bench.py:329` | `--checkpoints` 默认 `"080000"` | ⚠️ 与 act_v5 的存档（0025k–010k）**不匹配**：评 act_v5 必须显式写 `--checkpoints 002500` |
| `dagger_collect.py:40` | `act_v3/checkpoints` | 采集用的策略仍是老模型（遗留，未改） |
| `tools/probe_trim.py:18`、`tools/probe_p5.py:19` | `act_v3/checkpoints/080000/pretrained_model` | |
| `tools/probe_live.py:9`、`tools/probe_policy3.py:7` | `act_v2/checkpoints/080000/pretrained_model` | 旧相机时代 |
| `archive/probes/probe_policy.py`、`probe_policy2.py` | `act_v2/checkpoints/080000/pretrained_model` | 已归档 |

> 早先文档写「tools/probe_* 已同步」，与实际不符：4 个 probe 脚本分属 act_v2 / act_v3 两代。

## 4. 后续训练

```bash
# 微调（当前标准做法）：从 act_v3/080000 出发，在 v3b(164 集) 上训 1 万步
bash tools/train_v5.sh
# 超参：lr=5e-6, batch_size=8, num_workers=4, save_freq=2500, steps=10000
# 日志写 .../models/act-output/act_v5.log（同级，不放进 run 目录）
```

- 新 run 命名 `act_vN`（N 递增），输出目录 `models/act-output/act_vN` 必须事先不存在。
- 微调窗口约 2.5k–5k 步；继续训到 10k 已多次出现退化（见 `PROJECT_STATUS.md` `3）。
- **loss 不能当验收指标**：两次「loss 正常但真机崩」都发生在 loss 平稳段。

## 5. 旧版记载与更正（2026-11-16）

| 旧记载 | 实际情况 | 依据 |
|---|---|---|
| `act_smoke`（500/1000 步，1.2 G）存在，可删 | **磁盘上不存在**，也无对应日志 | 列 `models/act-output/` |
| act_v2 用 v2 `101 集` | v2 是 129 集；且该数据集已删除 | `PROJECT_STATUS.md` `2 |
| act_v3 用 v2 `119 集` | v3 = v2 + 15 集 DAgger = 144 集 | `PROJECT_STATUS.md` `2 |
| `infer_act.py:20` 指向 act_v3 | 已指向 `act_v5`，`DEFAULT_STEP=002500` | `infer_act.py:20-21` |
| `eval_bench.py:47` 指向 act_v3 | 现 `:51` 指向 act_v5 | `eval_bench.py:51` |
| `tools/probe_*.py` 的 `CKPT` 已同步 | 未同步：act_v2/080000 与 act_v3/080000 混用 | 见 `3 |
| 只列到 act_v3 | 现有四代：v2 / v3 / v4 / v5 | 列目录 |
