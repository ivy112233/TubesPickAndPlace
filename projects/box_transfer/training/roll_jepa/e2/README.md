# E2 · 用已有阶段标注给动作目标加权

[实验总表](../README.md) · [训练前的本地方案](design.json) · [本机结果与局限](../../../experiments/roll_jepa/e2_events_20261228/README.md)

目标是检验阶段切换附近的监督能否提高停止推送和开始抓取时的指令精度。在相同的留出轨迹上，放盒推送末拍附近的 Y MAE 从 E0 的 0.3263、E1 的 0.4670 降至 0.1238 mm。取盒从 0.1392、0.1403 降至 0.1263 mm，配对区间跨零。取盒伸爪平均仍晚 3.73 拍，已知失败片段没有触发闭爪。两份全量模型只用于离线诊断，未替换部署模型。

## 哪些时刻获得额外监督

[events.py](events.py) 只读取训练轨迹的已有标注来计算权重。每个中心和各随机窗口的位置、标注来源、权重哈希都记录在 `events/<task>/{train45,full50}.json`。按序列还原权重，避免重复存放逐帧数组。标注仅改变训练损失，模型输入、推理时间集成和控制接口均沿用 E0。

| 任务 | 事件中心，按指令拍号 | 换算 |
|---|---|---|
| 放盒 | 松爪 open、接触转推送 push、推送末拍 clear−1 | 每个 stages.csv 时间戳先用 searchsorted 对齐观测，再减 1 转到指令时钟 |
| 取盒 | 接触转反推 push_out、反推末拍 push_clear−1、开始伸爪 grasp、闭爪 close_on_box | 直接使用 ACT 审计清单的 stage_ticks |

接触转推送是轨迹规划中的边界，没有力传感器触碰真值。放盒 44 号和取盒 13 号的开度阈值切换晚于阶段标记 1 拍，预检发现后保留原中心并记录偏差。其余每任务 49 条均同拍。早期预检严格要求同拍，正式训练前将核验改为只接受 0 或 1 拍滞后，权重方案未改变。

令 d 为目标时刻距最近事件中心的绝对拍数。30 Hz 下，d ≤ 15 时权重为 5，d ≥ 30 时为 1，中间使用 `3 + 2 cos(π(d−15)/15)`。窗内包含 31 个最高权重帧，主指标只取 30 拍的半开窗口，与 E1 一致。窗口必须完整，中心间隔至少 60 拍。每个事件增加的权重总量为 180。两个连续动作块内，同一指令时刻的每次出现用相同权重。先求七维标准化 L1 均值，每段分别除以有效权重和。填充不计，原潜变量 MSE 保持不变。

随机窗口按任务、轨迹号及策略种子独立抽样。对有序中心先压缩相邻最短距离，在压缩网格无放回抽样，再还原间隔。允许偶然覆盖真事件。每条的权重直方图与 E2 完全相同。E0 已有的夹爪附近锚点采样保留，因此实际进入每批损失的权重总量会有差异。E1 与 E2 的总加权量也有区别，随机窗口是额外的时间位置对照。

## 对照与复现

按原 ACT 逐轨迹划分，放盒留出 1、18、27、35、45，取盒留出 6、11、27、30、36。三个策略种子 42、43、44，均 4000 次更新，最后一步入选。主比较使用 45 条训练模型。每项任务另外从头用 50 条训练 E2，种子 42。复用 [E0](../README.md#实验设计) 的视觉特征、骨干、采样、归一化与优化器。原 [E1](../E1.md) 的训练器哈希必须一致，留出评估逐项核验 E0、E1 历史结果。完整训练环境、原 ACT 审计清单、双相机 HDF5、放盒阶段标注、两份 E0 真实记录及 E0/E1 既有目录均需可读。

以下 Bash 命令在 `projects/box_transfer/` 下执行。新实验目录应当不存在。训练与 CUDA 核验需要可用 GPU。作图依赖 Matplotlib 和 Noto Sans CJK。所有步骤只读取本地离线数据。

```bash
set -e
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/..:$PWD/../../pyAgxArm"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
RUN="experiments/roll_jepa/e2_events_$(date +%Y%m%d_%H%M%S)"
CACHE=output/roll_jepa/20261227_white_table/cache
"$PY" -m roll_jepa.e2.events "$RUN"
"$PY" -u -m roll_jepa.e2.train "$RUN" > "$RUN/logs/train.log" 2>&1
"$PY" -u -m roll_jepa.e2.train "$RUN" --control > "$RUN/logs/control.log" 2>&1
"$PY" -m roll_jepa.e2.evaluate "$RUN"
"$PY" -m roll_jepa.e2.live "$RUN"
"$PY" -m roll_jepa.e2.figure "$RUN"
"$PY" -m roll_jepa.verify "$RUN/models" --cache-root "$CACHE" --device cpu
"$PY" -m roll_jepa.verify "$RUN/models" --cache-root "$CACHE" --device cuda
"$PY" -m pytest -p no:cacheprovider -q test/test_roll_jepa{,_metrics,_keyframes,_e1_eval,_e1_live,_e2_*}.py
../../.venv/bin/python -m pytest -rs -p no:cacheprovider test -q
"$PY" -m roll_jepa.e2.archive "$RUN"
(cd "$RUN" && sha256sum --check --quiet SHA256SUMS)
```

`evaluate` 和 `live` 拒绝覆盖既有结果。`figure` 根据已生成的 CSV 和 JSON 更新派生图片。`archive` 核对三代文件，打包代码快照并生成校验清单，所有文件应先写完。本机这轮额外保留人工分析的 README、缓存清理记录和测试日志。`source.zip` 是相关项目文件快照，不含原始数据、外部环境、历史权重或 SDK。

离线读取使用 [ReplayPolicy](../inference.py)，路径为 `RUN/models/<task>/full50_42/policy.pt`，`task` 取 `place` 或 `pick`。必须保留同目录 `complete.json`。不要覆盖 E0 的部署文件。
