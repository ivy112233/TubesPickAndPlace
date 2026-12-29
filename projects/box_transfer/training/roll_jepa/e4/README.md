# E4 · D455 目标框、当前盒位与剩余距离

[实验总表](../README.md) · [本地训练方案](design.json) · [本机结果](../../../experiments/roll_jepa/e4_d455_20261229/README.md) · [交互回放](../../../experiments/roll_jepa/e4_d455_20261229/live/viewer.html)

本目录只做离线计算。未修改 ACT、E0 及实机控制接口。E4 输入有 45 维，不能直接用旧 32 维入口加载。

## 训练和逐帧推理的共同约定

- **放盒指令**来自任务开始前的目标。对 45 条训练示范的 `collection_trial` 中的计划推距、计划 X 位置和常数项，最小二乘拟合到已标注盒心。用同一固定仿射映射给全部示范产生期望中心，按现有点选规则取整并锁定 98×93 的绿框。可在推理前传入计划中心或操作员点击中心。拟合使用训练集的结果标签，逐条预测不读该条的最终框。50 条全量重训仍用这份标定。不要把 E0 缓存中的放盒全局图或旧 UV 留在模型输入中。
- **取盒指令**由 [Startup](features.py) 在首拍前的真实画面检测。要求桌面区域有唯一合格盒盖，取末 16 个连续有效检测的四边中位数。试验前检查发现 19 条录像不足以形成一秒连续稳定检测，故统一用 16 帧。真实设备的工作区和稳定一秒门槛未改。用初始绿框中心纵坐标 v 生成半开停止框 `[190, v−46, 292, v+52]`，沿用 [E3 固定外缘标定](../../../experiments/roll_jepa/e3_history_20261228/goal_box/README.md)。01–05 号计划终点与其余示范相差 10 mm，也用同一框，防止试次编号成为输入。
- **时间顺序**由 [cache.py](cache.py) 读取 ACT 时间网格，选择时间戳不晚于当拍的最后一张非填充原图。每拍处理一次，重复观测也保留。取盒先重建启动检测，放盒先算计划中心。两项均从未标 640×480 的 D455 原片重画绿框。放盒先缩至 320×240，两任务最终缩至 160×120。腕相机和控制标签复用原 E0 缓存。
- **因果跟踪**以 [Tracker](tracker.py) 顺序读取带绿框的 BGR 画面。历史 SQL 只保存了已标画面及操作者或当时系统锁定的提示框，无法重做启动检测。历史回放从这份提示开始，后续算法与训练共用。按桌面走廊筛选饱和盒盖，去除已知绿线，使用可见前缘、提示框尺寸和最近观测估计当前框。只跟踪桌面区域。丢失时把可见性、当前坐标、速度、余量置零并保留丢失时长。支持度为启发式量，未校准。
- **数值输入**由 [features.py](features.py) 生成。沿用绿框图像和中心 UV。新增框通过数值坐标输入，显示用的其他彩色框不会画入策略图像。放盒余量为实测左缘减目标左缘，取盒余量为目标右缘减实测右缘，正数表示还需推。速度为过去 4 拍余量减少量除以 4，需连续可见 5 拍，单位 px/拍。失效时速度通道取零，可能与静止混淆。
- **流式复核**由 [Stream](policy.py) 每拍处理最新画面及当前实测状态，用 5 个盒框、17 拍本体历史计算输入。新轨迹必须重新建实例。[parity.py](parity.py) 逐拍核对两种取框顺序与离线批量特征。[verify.py](verify.py) 用两任务 02 号训练轨迹抽查推理，原始容差为 `rtol=0.001, atol=0.0001`，计时含跟踪、D455 预处理、状态构造和模型查询，不含图像采集、腕图缩放、时间集成或控制。

## 模型与对照

| 名称 | 额外启用的列 | 作用 |
|---|---|---|
| E2 | 原始 32 维 | 已归档基线，沿用旧标签 |
| E4-0 | 无 | 改为启动提示，检查提示来源、渲染、UV 及归一化的合并影响 |
| E4-A | 32–35 | 加入停止框四边。放盒由现有目标中心和固定尺寸决定，主要改变编码 |
| E4-B | 36–40 | 在 A 上加入当前框四边及可见性 |
| E4-C | 41–44 | 在 B 上加入 tanh(余量/12)、裁到 ±3 的速度、支持度及截到 15 拍的丢失时长 |

所有 E4 模型都预留 13 列。框按固定原点偏移和 64 px 比例缩放，未启用列恒零。扩充首层时追加零权重，不消耗随机数。每个种子下 A/B/C 与 0 组共享初始权重，程序检查首次前向损失及未使用列。视觉骨干冻结，输入归一化除 UV 和新增列外与 E2 完全相同。训练期保留 [E2 事件加权](../e2/README.md)、每批 112 个常规锚点和 16 个夹爪附近锚点、AdamW 及固定 4000 步。无选优。

每任务 50 条分开训练。放盒留出 01/18/27/35/45，取盒留出 06/11/27/30/36，种子 42/43/44。先按每条轨迹平均种子，再做 5⁵ 次配对重采样，报告描述性 95% 区间。E4-0 只训练 45 条。A/B/C 各自另用 50 条重训种子 42。主要判据和历史窗口见 [design.json](design.json)。[clean_track.py](clean_track.py) 与 [clean.py](clean.py) 是看到测量局限后追加的探索性对照，6 份重训权重放在 `clean/models/`。先在原片跟踪，再给视觉分支画同一绿框，按相同顺序验证。历史记录缺少未标原片，不能用这组模型替代正式回放。

## 复现命令

从 `projects/box_transfer` 执行。需要已有 ACT 导出、原片、E0 缓存和失败实录、E2 归档和本机视觉骨干。使用 CUDA 训练，离线统计用 CPU。可用以下命令在独立目录重建，主实验两任务也可分别用 `--tasks place` 和 `--tasks pick`。保留现有封存目录。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/..:$PWD/../../pyAgxArm"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=/home/danny/miniforge3/envs/umi_blackwell/bin/python
RUN=$(mktemp -d experiments/roll_jepa/e4_repeat.XXXXXX)
mkdir "$RUN/logs"
cp training/roll_jepa/e4/design.json "$RUN/"
for step in cache train evaluate quality live viewer probes response figure clean_track clean
do
    "$PY" -m "roll_jepa.e4.$step" "$RUN" > "$RUN/logs/$step.log" 2>&1
done
"$PY" -m roll_jepa.e4.clean "$RUN" --score
"$PY" -m roll_jepa.e4.verify "$RUN" --device cuda
"$PY" -m roll_jepa.e4.verify "$RUN" --device cpu
"$PY" -m roll_jepa.e4.parity "$RUN"
"$PY" -m pytest -q -p no:cacheprovider test/test_roll_jepa{,_metrics,_keyframes,_e1_eval,_e1_live,_e2_*,_e3_*,_e4_*}.py
../../.venv/bin/python -m pytest -rs -p no:cacheprovider test -q
"$PY" -m roll_jepa.e4.archive "$RUN"
```

[archive.py](archive.py) 核验源数据、输入顺序、训练对照、逐拍表、预测哈希和跨设备例外。写好该次的 `README.md` 后再加 `--seal` 生成源码快照和校验清单。检查已有封存只需在实验目录运行 `sha256sum --check --quiet SHA256SUMS`。
