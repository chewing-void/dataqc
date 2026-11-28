# dataqc

**Project page: https://chewing-void.github.io/dataqc/**

Physical / semantic quality control for [LeRobot](https://github.com/huggingface/lerobot) robot-learning datasets (v2.1 and v3.0),
with an **injection benchmark** (per-operator recall on corruptions with known ground truth) and **human audits** (precision on real alerts).

面向 LeRobot 格式（v2.1 / v3.0）具身数据集的物理/语义层质检工具。每个算子都配有**注入式评测**（已知真值的合成损坏上的召回率）和**人工抽检**（真实告警上的精度）。

> Structural checks (schema, indices, stats recomputation) are already covered by existing tools such as trajlens; run one of them first. dataqc does not redo them.
> 结构层检查（schema、索引、统计量复算）已有现成工具（如 trajlens），建议先跑；本项目不重复。

## Operators / 算子

| operator | what it flags | 检查内容 |
|---|---|---|
| `timing` | dropped frames, timestamp jitter, non-monotonic time, frame-index gaps | 丢帧、时间戳抖动/倒退、帧号断档 |
| `static` | idle robot ≥1 s at start/end or ≥2 s in the middle | 开头/结尾 ≥1 s、中间 ≥2 s 的静止段 |
| `spike` | isolated single-frame impulses in the action stream (teleop engage/release edges excluded) | 动作指令中的孤立单帧尖峰（排除遥操作接管/松手边沿） |
| `gripper` | gripper command toggling ≥3 times within 1 s | 1 s 内夹爪指令开合 ≥3 次 |
| `consistency` | action ↔ state-change mismatch or time shift (ridge model, lag search) | 动作与状态变化不一致或存在时间错位 |
| `sync` | camera ↔ robot-state time offset, camera/data frame-count mismatch | 相机与状态时间错位、帧数不一致 |
| `image` | blur (contrast-normalised), exposure, camera freeze while the robot moves | 模糊、曝光异常、机器人在动但画面冻结 |
| `duplicate` | near-duplicate episodes (adaptive to dataset self-similarity) | 近重复 episode（阈值随数据集自相似度自适应） |

All thresholds are scale-free: they are expressed relative to statistics fitted on the dataset itself (typical step size, action residual percentiles, per-camera sharpness, nearest-neighbour distances).
所有阈值都相对数据集自身统计量定义，可跨机器人、单位和控制频率使用。

## Results / 结果

Developed on `lerobot/droid_100` and `lerobot/berkeley_cable_routing`; thresholds then **frozen** (`results/frozen_v2.json`) and evaluated once on a held-out dataset never touched during development, `lerobot/utaustin_mutex` (1,500 episodes).
在 droid_100 与 cable_routing 上开发，阈值冻结后在从未接触过的留出集 utaustin_mutex（1,500 条）上评测。

**Held-out human audit / 留出集人工抽检** (61 alerts, sampling fixed in advance; `results/audit_heldout/`)

| operator | alerts | true / false / unsure | precision [95% CI] |
|---|---|---|---|
| image | 284 | 17 / 3 / 0 | **0.85** [0.64, 0.95] |
| static | 10 | 10 / 0 / 0 | **1.00** [0.72, 1.00] |
| spike | 14 | 4 / 10 / 0 | 0.29 [0.12, 0.55] |
| gripper | 8 | 1 / 7 / 0 | 0.13 [0.02, 0.47] |
| sync | 6 | 1 / 1 / 4 | too few |
| consistency | 3 | 0 / 0 / 3 | not human-verifiable |
| **alert-weighted** | 325 | | **0.81** |

**Injection benchmark on the held-out set / 留出集注入评测** (40 episodes per cell; `results/mutex/bench.md`)
- 9 of 11 corruption types reach recall ≥ 0.97 at the two stronger of their three strengths: dropped frames, timestamp jitter, idle insertion, action spikes, gripper chatter, blur, under-exposure, camera freeze, near-duplicates. (The weakest strength of several types is deliberately below the operator threshold, where a miss is expected.)
- **Did not transfer**: video offset (2 / 4 frames: recall 0.03 / 0.15) and action–state shift (2 / 4 frames: 0.07 / 0.68). Actions in this dataset are very smooth; the action→state fit is almost flat across lags 0–6 (R² 0.61–0.67), so time shifts are not identifiable.
- 11 种损坏中 9 种在三档强度的较强两档召回 ≥ 0.97；视频延迟与动作错位检测在该数据集上**未能迁移**。

**Development audit / 开发集人工抽检** (74 alerts): precision of the first version was **0.45**; the false-alarm mechanisms found (teleop release edges, Euler-angle gimbal lock, short-episode statistical noise, boundary lags) were fixed. Numbers re-measured on the same labels are dev-set numbers and are not reported as precision. Full log: [`docs/DEVLOG.md`](docs/DEVLOG.md).

### Real data issues found / 发现的真实数据问题
- `lerobot/utaustin_mutex`: for episodes 681 and 1376 the third-person camera's `file_index / from_timestamp` points past the end of the previous video file; the frames are actually at the start of the next file (213 frames = 10.65 s and 343 frames = 17.15 s, exactly where the following episodes begin).
- `lerobot/berkeley_cable_routing`: the repo still contains 1,000 v2.1 per-episode parquet files next to the v3 `file-000.parquet`; globbing `data/**/*.parquet` reads the first 1,000 episodes twice. Every episode also ends with a repeated state.
- `lerobot/droid_100`: end-effector orientation is stored as Euler angles; near gimbal lock roll/yaw swing in opposite directions. Converting to integrated rotation vectors raises the action→state fit from R² 0.62 to 0.81.

### Auto-annotation / 自动标注 (`results/annotate_eval.json`)
- Gripper grasp/release events from the command, verified against the gripper state: 95.3% (droid_100) and 95.9% (utaustin_mutex) of commands are executed within 1 s.
- Sub-task segments (reach → hold → move → … → retreat) plus idle segments; on utaustin_mutex 98.9% of episodes have the same grasp count as the mode of their task (50 tasks).
- QC scores do **not** predict task success on droid_100 (AUC 0.44, 19 failures); QC and task success are different things.

## Quick start / 快速开始

```bash
uv sync                      # Python ≥ 3.12
python scripts_download.py lerobot/droid_100          # -> data/lerobot__droid_100

dataqc scan     data/lerobot__droid_100 --out out/droid --cache cache/droid
dataqc bench    data/lerobot__droid_100 --out out/droid --cache cache/droid --n 40
dataqc audit    data/lerobot__droid_100 --scan out/droid --out out/droid_audit --cache cache/droid
#   open out/droid_audit/index.html, label each alert, export labels.json
dataqc precision out/droid_audit/items.json labels.json
dataqc annotate data/lerobot__droid_100 --out out/droid
```

- Thresholds: `src/dataqc/ops.py` → `DEFAULT_CFG`; override with `--cfg my.json`.
- State layouts that `info.json` does not describe (e.g. DROID's Euler angles) are set in `scan.PRESETS`.
- The gripper is assumed to be the last state/action dimension (`--gripper-dim` to change); a constant gripper channel disables the gripper operator.
- `audit` renders, for every sampled alert, an evidence sheet and an MP4 of all cameras side by side with the flagged frames boxed in red; labels are stored in the browser and exported as JSON.

## Evaluation protocol / 评测协议
- **Recall**: each injector × strength corrupts 40 episodes that the target operator did not flag before injection; recall with Wilson 95% intervals, plus cross-talk (other operators newly firing). Image corruptions are applied to decoded frames and go through the same feature code as real data.
- **Precision**: human labels on sampled real alerts. Labelling rule: judge only whether the operator's factual claim holds (not severity); "unsure" is excluded.
- **Held-out discipline**: thresholds and source hashes frozen before the held-out set was downloaded; after freezing only two crash fixes (camera with no frames) were made, no thresholds changed.

## License
MIT
