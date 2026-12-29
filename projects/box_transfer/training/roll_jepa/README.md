# 白桌抓放 · 轻量 Roll-JEPA

## 实验索引

真机 `--policy roll-jepa` 加载 **E0**，`--policy roll-jepa-e2` 加载 **E2**，`--policy roll-jepa-e3-c` 加载 **E3-C**。三个版本均按任务分别用 50 条全量权重，ACT 路由保持原样。见[放盒](../../docs/placement_validation.md)和[取盒](../../docs/pick_validation.md)。Y MAE 是推送结束附近 30 拍的集成指令平均绝对误差，单位 mm。每种方法按相同的 5 条验证轨迹和 3 个种子计算。50 条全量模型单独保存，未用于这张表的精度比较。

| 编号与方法 | 放盒 Y MAE ↓ | 取盒 Y MAE ↓ | 本机结果 | 50 条全量模型目录 |
|---|---:|---:|---|---|
| [E0 原始 Roll-JEPA](#实验设计) | 0.3263 | 0.1392 | [原报告](../../output/roll_jepa/20261227_white_table/report/README.md) · [接口核验](../../output/roll_jepa/20261228_integration/README.md) | [放盒](../../output/roll_jepa/20261227_white_table/place/full50_42/) · [取盒](../../output/roll_jepa/20261227_white_table/pick/full50_42/) |
| [E1 动作预测误差加权](E1.md) | 0.4670 | 0.1403 | [实验报告](../../output/roll_jepa/20261228_E1_keyframes/README.md) | [放盒](../../output/roll_jepa/20261228_E1_keyframes/place/full50_42/) · [取盒](../../output/roll_jepa/20261228_E1_keyframes/pick/full50_42/) |
| [E2 阶段事件加权](e2/README.md) | 0.1238 | 0.1263 | [实验报告](../../experiments/roll_jepa/e2_events_20261228/README.md) · [四组配对比较](../../experiments/roll_jepa/e2_events_20261228/eval/README.md) | [放盒](../../experiments/roll_jepa/e2_events_20261228/models/place/full50_42/) · [取盒](../../experiments/roll_jepa/e2_events_20261228/models/pick/full50_42/) |
| [E3-A 仅保留短历史](e3/README.md) | 0.2387 | 0.1289 | [实验报告](../../experiments/roll_jepa/e3_history_20261228/README.md) · [五组配对比较](../../experiments/roll_jepa/e3_history_20261228/eval/README.md) | [放盒](../../experiments/roll_jepa/e3_history_20261228/models/E3-A/place/full50_42/) · [取盒](../../experiments/roll_jepa/e3_history_20261228/models/E3-A/pick/full50_42/) |
| [E3-B 随机遮蔽运动历史](e3/README.md) | 0.2447 | 0.1611 | [实验报告](../../experiments/roll_jepa/e3_history_20261228/README.md) · [五组配对比较](../../experiments/roll_jepa/e3_history_20261228/eval/README.md) | [放盒](../../experiments/roll_jepa/e3_history_20261228/models/E3-B/place/full50_42/) · [取盒](../../experiments/roll_jepa/e3_history_20261228/models/E3-B/pick/full50_42/) |
| [E3-C 按转折调节历史梯度](e3/README.md) | 0.1163 | 0.1261 | [实验报告](../../experiments/roll_jepa/e3_history_20261228/README.md) · [五组配对比较](../../experiments/roll_jepa/e3_history_20261228/eval/README.md) | [放盒](../../experiments/roll_jepa/e3_history_20261228/models/E3-C/place/full50_42/) · [取盒](../../experiments/roll_jepa/e3_history_20261228/models/E3-C/pick/full50_42/) |
| [E4-0 统一启动提示](e4/README.md) | 0.1132 | 0.1313 | [实验报告](../../experiments/roll_jepa/e4_d455_20261229/README.md) · [五组配对比较](../../experiments/roll_jepa/e4_d455_20261229/eval/README.md) | 仅留出对照 |
| [E4-A 停止目标框](e4/README.md) | 0.1166 | 0.1312 | [实验报告](../../experiments/roll_jepa/e4_d455_20261229/README.md) · [五组配对比较](../../experiments/roll_jepa/e4_d455_20261229/eval/README.md) | [放盒](../../experiments/roll_jepa/e4_d455_20261229/models/E4-A/place/full50_42/) · [取盒](../../experiments/roll_jepa/e4_d455_20261229/models/E4-A/pick/full50_42/) |
| [E4-B 加当前盒框](e4/README.md) | 0.1170 | 0.1291 | [实验报告](../../experiments/roll_jepa/e4_d455_20261229/README.md) · [五组配对比较](../../experiments/roll_jepa/e4_d455_20261229/eval/README.md) | [放盒](../../experiments/roll_jepa/e4_d455_20261229/models/E4-B/place/full50_42/) · [取盒](../../experiments/roll_jepa/e4_d455_20261229/models/E4-B/pick/full50_42/) |
| [E4-C 加距离与速度](e4/README.md) | 0.1239 | 0.1650 | [实验报告](../../experiments/roll_jepa/e4_d455_20261229/README.md) · [五组配对比较](../../experiments/roll_jepa/e4_d455_20261229/eval/README.md) | [放盒](../../experiments/roll_jepa/e4_d455_20261229/models/E4-C/place/full50_42/) · [取盒](../../experiments/roll_jepa/e4_d455_20261229/models/E4-C/pick/full50_42/) |

E2 相比 E0 的放盒在全部五条验证轨迹上改善。取盒差值区间跨零，历史停滞段仍未触发闭爪。表格使用统一重放口径，无法代替盒子实际位移和成功率测量。

E3 的取盒主指标为伸爪绝对时差，表中保留反推 Y MAE 方便纵向比较。E2、E3-A、E3-B、E3-C 的伸爪时差分别为 3.73、3.87、3.27、3.73 拍。四版在[复位后停滞片段](../../experiments/roll_jepa/e3_history_20261228/live/README.md)均未触发伸爪。另有独立的 [D455 反推停止框演示](../../experiments/roll_jepa/e3_history_20261228/goal_box/viewer.html)，未输入 E3。

E4 训练与逐帧推理共用取框程序。E4-0、A、B、C 的取盒伸爪绝对时差分别为 3.73、3.73、3.73、3.80 拍。C 在放盒历史片段里较早减弱前推，随后仍有前推指令。取盒复位后均未恢复伸爪。[打开 E4 画面及指令对照](../../experiments/roll_jepa/e4_d455_20261229/live/viewer.html) · [画框前跟踪补充实验](../../experiments/roll_jepa/e4_d455_20261229/clean/README.md)

### 文件管理

- 实现和复现方法放在本目录，测试放在 [test](../../test/)。E2 起，每轮新离线实验使用 `experiments/roll_jepa/<方法>_<日期>/`。权重、事件清单、统计、回放、日志分别位于 `models/`、`events/`、`eval/`、`live/`、`logs/`。E2 随机窗口存于 `control/`。E3 复用 E2 事件，转折分数存于 `phase/`，错位对照位于 `models/C-random/`，两种对照均不参与部署。每次新增结果在本表加一行。
- `output/roll_jepa/` 里的 E0、E1 和接口核验保留原址，E0 的 `cache/` 被各轮训练、核验和重放共同读取。原 ACT 导出和真机反馈仍在 `output/`。不复制历史权重或原始图像到新实验。模型目录中保留 `policy.pt` 与 `complete.json` 的配对关系。
- E4 的 `cache/` 只存重建的 D455 特征、坐标和索引，腕部特征复用 E0。`clean/` 保存先跟踪后画框的独立补充实验。`verify/` 为单帧推理与整段输入复核。
- `output/` 与 `experiments/` 由 Git 忽略。备份实验需要单独保留本地数据。E0 的校验清单从项目目录解析，源码对应 E0 原 ZIP 快照。E1 至 E4 的 `SHA256SUMS` 均从该轮目录解析。不要用当前工作区变化覆盖历史清单。

## E0 原始实验

[训练首页](../README.md) · [本机实验报告](../../output/roll_jepa/20261227_white_table/report/README.md) · [交互回放](../../output/roll_jepa/20261227_white_table/report/replay.html)

在 `projects/box_transfer/` 下运行。脚本只读本地 ACT 导出和录像，所有结果写到新实验目录，不加载机械臂控制器。训练数据、权重和报告保存在本机，Git 不跟踪 `output/`。

## 实验设计

依据 [Yang 等的 Roll-JEPA 第 3 节](https://arxiv.org/html/2612.37438v2#S3)独立实现。参考[作者的冻结骨干配置](https://github.com/teee000/Roll-JEPA/blob/main/benchmarks/libero/README.md#training-schedules)。两任务共用同一结构和超参数，分开初始化、计算归一化统计、优化和保存。没有加载 ACT 学到的参数。

- 仅使用 [prepare.py](prepare.py) 中固定哈希的两份审计清单，按 trial 和对应的 HDF5 文件名读入。放盒用 `output/placement_policies/20261211_1412`，取盒用 `output/pick_policies/20261224_pick50`。不要对现有放盒录像目录重新批量导出。缓存记录每份 HDF5、相对 TCP 标签和特征文件的 SHA-256。
- 采用 [ACT 读帧与缩放](../train_placement.py) 和[相对 TCP 标签](../relative_tcp.py)。相机顺序为带绿框的 D455、腕部 D435，均为 160×120 RGB。放盒框来自示范结束时标注的目标，推理前必须预先给定期望落点。取盒框是首帧核对过的初始盒框。目标在本条轨迹中保持不变。
- 轻量化改动包括截取 ImageNet ResNet-18 到 layer3，冻结卷积和批归一化，2×2 平均池化后缓存 4×5×256 的 FP16 特征。两路共用带位置参数的单层注意力模块，每个视角保留一个 128 维查询输出。MLP 同时接收双视角表示和本体状态。后者含关节、开度、正解 TCP 位置、与 4 拍和 16 拍前的差分及归一化目标中心。轨迹开头以首帧补历史。不使用阶段、试次编号、未来反馈或剩余时间。
- [model.py](model.py) 在同一条示范的 t 和 t+16 共享编码器及动作头。两个时刻分别预测其后 16 拍，预测器在 t 的视觉表示上依次使用四组各 4 拍的归一化专家动作。只在第 4 次更新后计算与 t+16 视觉表示的 MSE，两个端点均有梯度。总损失为两段有效动作 L1 与此 MSE 之和，各权重为 1。推理去掉预测器。不预测未来视频。
- [train.py](train.py) 按轨迹划分后，仅在训练部分计算状态和逐步动作统计，排除末尾填充。每步从有效起点均匀抽 112 对，再从夹爪指令变化超过 2 mm 的前后 32 帧抽 16 对。所有窗口必须存在第 2 个锚点，只对第 2 段末尾填充做掩码。AdamW 共 4,000 步，峰值学习率 0.0007，前 200 步线性预热，余弦降至峰值的 5%，权重衰减 0.01，梯度范数上限 1。固定用最后一步。
- 每任务原 45/5 划分运行 42、43、44 三个种子。每个种子用相同的动作网络初值、采样顺序和两端动作监督运行 `no_future`，只移除预测器和未来损失。再以 42 号种子用全部 50 条从头重新训练。全量模型只检查载入、输入一致性和速度，不计入留出评估。可复现训练协议和统计过程，不保证跨设备逐位一致。

## 复现

需要原工作站上的 HDF5、放盒 `stages.csv`、两份相对 TCP ACT 权重、已应用 Piper 补丁的 ACT 工作副本，以及本地 torch hub 的 `resnet18-f37072fd.pth`。训练环境为 Python 3.9.18、PyTorch 2.7.1+cu128、torchvision 0.22.1、NumPy 1.24.4、SciPy 1.11.4、h5py 3.14.0、OpenCV 4.7.0。GPU 仅用于离线计算。新输出约占 4 GiB，其中大部分是特征缓存。

```bash
set -e
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/..:$PWD/../../pyAgxArm"
UPSTREAM="$HOME/.cache/box_transfer/act"
RUN="output/roll_jepa/reproduction_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
PYTHONPATH="$PYTHONPATH:$UPSTREAM:$UPSTREAM/detr" "$PY" training/roll_jepa/act_baseline.py "$RUN/act" > "$RUN/act.log" 2>&1
"$PY" -u -m roll_jepa.prepare "$RUN" > "$RUN/prepare.log" 2>&1
"$PY" -u -m roll_jepa.train "$RUN" > "$RUN/train.log" 2>&1
"$PY" -m roll_jepa.evaluate "$RUN" > "$RUN/eval.log" 2>&1
"$PY" -m roll_jepa.verify "$RUN" --device cpu
"$PY" -m roll_jepa.verify "$RUN" --device cuda
"$PY" -m roll_jepa.trace_report "$RUN"
"$PY" -m pytest test/test_roll_jepa*.py -q
```

前两步数据和模型目录拒绝覆盖。同一运行再次评估会更新预测和派生报表。历史比较用 ACT 现有最佳检查点，每条原留出轨迹密集回放，另与历史每条 32 起点的汇总结果比对。报告按轨迹等权，见 [evaluate.py](evaluate.py) 和 [metrics.py](metrics.py)。评估脚本会拒绝全量权重、来源哈希不一致和划分不符。

## 离线调用

使用上面的 PYTHONPATH。每个模型目录保留 `policy.pt` 和其校验文件 `complete.json`。权重内含视觉骨干和归一化统计。以下示例从一条训练录像读取已经标注的两幅图，仅检查接口。

```python
from pathlib import Path
import numpy as np
from roll_jepa.inference import ReplayPolicy
from roll_jepa.prepare import manifest
from train_placement import CAMERAS, read_trial

run = Path("output/roll_jepa/20261227_white_table")
task = "place"  # 取盒用 "pick"
policy = ReplayPolicy(run / task / "full50_42/policy.pt", task, device="cpu")
root, rows, _ = manifest(task)
row = rows[1]
ep = read_trial(root / "episodes" / row["hdf5"])
t = 16
rgb = np.stack([ep[c][t] for c in CAMERAS])
chunk = policy.predict(rgb, ep["qpos"][max(0, t-16):t+1], row["goal_xyxy"], row["source_size"])
```

输入必须为同一轨迹、30 Hz、截止当前拍的连续反馈，正常传最近 17 帧，只有启动期可以不足。输出形状 16×7，前 3 维是基座系相对当前实测 TCP 的米制位移，中间 3 维是相对当前朝向的工具系旋转向量（弧度），最后是绝对总开度（米）。整块共用同一锚点。默认只将开度裁到 0–90 mm，`raw=True` 可取审计用原始输出。

离线调用本身不连接设备。单独的 16 步验证适配已接入[放盒](../../docs/placement_validation.md#roll-jepa-白桌放盒)和[取盒](../../docs/pick_validation.md#roll-jepa-取盒)。通过 `--policy roll-jepa` 选择全量模型，不能直接替换 50 步 ACT 检查点。回放不评估偏离专家轨迹后的恢复、碰撞、抓稳或最终落点。
