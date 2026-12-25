# 真机单次录制

在仓库根目录运行 [record_real.py](record_real.py)。每次只执行一条任务，每次新建目录。默认输出到 `datasets/real_station/<北京时间>_<机械臂>_<任务>/`。可用 `--output /其他磁盘/目录` 改父目录。

[工作站首页](../README.md) · [A 臂中央码流程](../projects/tube_sorting/docs/central_auto.md) · [B 臂白桌放盒](../projects/box_transfer/docs/placement_validation.md)

A 臂录制使用中央码视觉伺服流程。Grid02 的模型自检和专用参考数据见 [PPO 说明](../projects/tube_sorting/ppo/README.md#为什么还需要工位参考)。2026-12-16 的原始 A、B 臂录制已删除，后文按日期列出的运行结果仅作历史记录。

## 先看命令参数

```bash
.venv/bin/python scripts/record_real.py --help
```

## 分别录制 A 臂和 B 臂

关闭占用相机的 RealSense Viewer、ROS 相机节点和其他控制程序。先按原工位流程接好并激活当次机械臂的 CAN。脚本根据 [USB 序列号配置](../projects/tube_sorting/config/can_adapters.yaml) 识别接口，要求 1 Mbit/s、UP、ERROR-ACTIVE，不修改总线。可用以下命令只读检查接口。

```bash
.venv/bin/python projects/tube_sorting/common/hardware/can_binding.py
```

2026-12-16 两台适配器接入时的实测映射如下。接口名可能随插拔变化，运行时会打印当次控制与录制共用的接口。序列号识别 USB 适配器，若调换过 CAN 线，请沿线核对机械臂。

| 机械臂 | 当时接口 | USB 位置 | 适配器序列号 |
| --- | --- | --- | --- |
| A 单管抓放 | can0 | 3-7.2 | `002100445547570420303135` |
| B 整盒搬运 | can1 | 3-7.1 | `002B002F4648571020303731` |

**以下两条命令会驱动实机，请分开执行。** 每次先确认空爪、工位和标定一致、运动路径及线缆净空、人员离开工作区并能现场中止。省略 `--execute` 时仅做预检，不驱动机械臂。B 预检会核对已接入的 D435i，加载 V8-C 权重并测试 CUDA 推理。录制层不会先回零、改变开度或要求指定关节姿态。

第一次用 A 从盒 1 的 G4 抓取一支管并插入盒 2 的 E4。执行参数照用现有五组脚本的第一组，含 25 mm 固定净空估算、自动松爪、按压和回撤。需要当前前移 75 mm、抬高 13 mm 的工位，源槽有管、目标槽空。运行时会直接开始。启动前请目视确认空爪，无需预先张开。移到观察位前，程序检查夹爪反馈时效，并将初始开度记入 `hover/destination/run_report.json` 的 `initial_width_m`，不设启动开度门槛。

```bash
.venv/bin/python scripts/record_real.py A --slots G4 E4 --execute
```

A 复用 [中央码自动插管](../projects/tube_sorting/docs/central_auto.md)。本轮视觉识别和空爪精对准决定任务 XY，历史 H3、D9 平面坐标只用于离线路径预检。程序仍按 25 mm 基准核对竖向净空、入槽深度和本轮高度偏差。仅支持原五组中的一对。选后四组仍需满足原程序对上一组占用变化的复核。需要原实验性管槽对准时追加 `--tube-slot`。按 Ctrl+C 由原流程处理中止。中断时检查是否仍持管，禁止直接重启。运行完成后仍需目视确认入槽。

第二次用 B，复用 [整盒放置验证的 V8-C 入口](../projects/box_transfer/scripts/validate_placement.py)，默认从右侧盒座取盒。左侧盒座可用 `--side left`。

```bash
.venv/bin/python scripts/record_real.py B --side right --execute
```

1. 预览开始即录制。在左侧 D455 画面点击白桌上的目标中心，核对完整绿框。目标框保存在原图像素坐标系中。
2. 确认现场可执行后，点击右下角绿色启动按钮。原程序会检查反馈和停稳状态，从当前位置到 P0，自行控制张爪、取盒。无需事先回零或手动设置夹爪开度。
3. P5 停稳并确认持盒后自动切换至 V8-C，完成放置、推盒和撤手。主程序检查回零路径并执行回零、确认保持。请目视复核盒子实际落点，目标框只表示期望位置。
4. 按 Esc、q 或关闭窗口可中止，在策略阶段按 s 提前结束。预览退出、任务中断、未确认回零或保持都会保留数据并标为未完成。

## 相机和吞吐检查

| 任务 | 腕部 | 侧面 | 全局 |
| --- | --- | --- | --- |
| A | D435 / 801212071416 | D415 / 211622069098 | D455 / 324422300699 |
| B | D435i / 140122074456 | D415 / 211622069098 | D455 / 324422300699 |

可在现场先试录 10 秒。此模式只连接三台相机、编码写盘并核对视频，不连接 CAN。输出包含就绪前的约 1 秒视频。正式运行自带三路编码及 CAN 数据就绪检查，无需先执行试录。

```bash
.venv/bin/python scripts/record_real.py A --probe 10
.venv/bin/python scripts/record_real.py B --probe 10
```

录制 640×480、目标 30 FPS 的彩色原图视频，不开深度和 IMU。三路解码后的 BGR 图像约 83 MB/s。每路用独立线程做 H.264 编码，队列最多缓存 30 张，队列满时记丢帧并报错。每台相机只开一个流，A 复用腕部流完成标定检查和识别，B 直接从主程序的 D455、D435i 取未叠加标注的原图，D415 仅参与录像。启动要求目标盘至少有 1 GiB 空闲，低于 512 MiB 报错。B 还会写入原程序的策略轨迹和导出视频，已有单次轨迹数据库约 1.2 GiB，实际大小随时长变化。建议在目标盘留出数 GiB。

查看终端输出和 `capture.json` 中的实测帧率、`queue_peak`、`queue_drops`、`skipped_numbers`、`max_gap_ms` 和视频大小估计 `video_mib_per_min`。队列丢帧、超过 500 ms 的断流、写盘异常或视频帧数不符会标记本次采集不完整。短时设备跳帧单独统计。试录负载不包括真机控制与识别。2026-12-16 用 B 主程序双路取流加 D415 和被动 CAN 监听做静止联录，三路约 29.76–30.06 FPS，共 540 帧，未检测到跳帧或队列丢帧。实机运动时需查看当次统计。

## 录制输出与仿真数据

- `episode.json` 保存任务参数、相机身份、CAN 绑定和法兰系工具偏移。先看 `result.json` 的任务结果和 `capture.json` 的采集完整性。中断也保留本次目录。
- 每路 `*.mp4` 是无标注、无补帧的视频。`*.frames.csv` 逐帧记录从 0 开始的视频索引、主机接收时间、设备帧号、设备时间和时钟域。时间对齐使用表中的 `source_stamp_ns`，不能用帧号除以 30 代替真实时间。
- `*.intrinsics.json` 记录实际彩色流的 K 矩阵和 RealSense 原生畸变模型。D455 的 inverse Brown-Conrady 需要按该模型处理。A 另存现有腕部手眼标定 `handeye.json`。脚本没有标定 B 腕部和两台固定相机相对机械臂基座的外参。
- `arm_state.csv` 通过只读 SocketCAN 监听，使用本仓库 SDK 解码。每秒最多 100 行，记录六轴角度、基座系法兰 XYZ、固定轴 XYZ 欧拉角、夹爪开度和力、控制器状态与错误码，单位为 rad、m、N。每行使用各组最新反馈，组内原始时间见末尾各 `*_ns` 列。夹爪力保留反馈符号。
- `alignment.csv` 用主机 Unix 纳秒将每路视频的每帧映射到最近的状态行。两种索引都从 0 开始，不计表头。`state_minus_frame_ns` 为状态时间减视频接收时间，超出状态覆盖范围留空。CAN 使用内核接收时间，图像使用 SDK 返回后的主机时间。此方法不补偿曝光和传输延迟，不提供硬件同步。
- `stages.csv` 给出阶段边界。A 的 `hover/`、`upright/`、`insert/` 保存原流程报告。B 的 `action.csv` 记录原驱动下发的关节或夹爪目标，空栏表示本次未下发该分量。B 的 `validation/<本次验证目录>/` 保留原程序生成的 `result.json`、目标框图 `goal_d455.png`、策略记录 `actions.csv`、`act_trace.sqlite3` 和成功导出的视频。

## 2026-12-16 离线测试记录

2026-12-16 A 抬升后与转运前取消重复的目标力下限判定。以下测试 225 项通过，跳过 0 项，G4 → E4 离线预检通过。使用 21:57 场次的原始抬升后反馈离线回放，5 帧力幅值为 0.245～0.252 N，开度 5.67 mm，接触监测通过。该场次没有转运前数据，转运前分支按相同读数模拟。未驱动真机。

```bash
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_central_grip,test_central_pick_evidence,test_central_grasp,test_central_lift,test_central_g4_replay,test_central_hover,test_central_auto}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```

2026-12-16 A 静止采样及闭爪复核更新后，以下测试通过 362 项，跳过 0 项。G4 → E4 离线预检通过。21:52 场次的记录显示，闭爪调节与下一检查点相隔 2.41 ms，首次读取的两路时间戳均相同。离线用同场 `arm_state.csv` 的下一组新反馈代替重复读取，复核窗口的力幅值中位数为 0.244 N。后续再调节与复核仅在模拟设备上测试，未执行实机动作。

```bash
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_central_grip,test_central_pick_evidence,test_central_grasp,test_central_lift,test_central_g4_replay,test_central_hover,test_central_auto,test_central_upright,test_central_insert,test_observation2_cycle}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```

2026-12-16 A 抬升力控更新后，以下测试通过 328 项，跳过 0 项。预检和测试均未驱动机械臂。21:42 场次未保留完整记录，测试用已知读数模拟恢复及故障分支，另用 12 月 15 日的 G4 记录回放。参见[暂停补夹说明](../projects/tube_sorting/docs/central_auto.md#五组自动抬升的暂停补夹)。

```bash
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_central_grip,test_central_lift,test_central_g4_replay,test_central_pick_evidence,test_central_hover,test_central_auto,test_central_five,test_observation2_cycle,test_all_movej}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```

取消默认五组流程的历史 XY 比较后，以下回归测试 147 项通过，跳过 0 项。G4 → E4 录制入口离线预检通过。用 2026-12-16 的现场数据回放，21:34 的空爪和架体检查通过，21:37 的空爪检查通过，后一次没有源槽观测可供检查。未执行实机动作。

```bash
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_central_five,test_central_auto,test_central_hover,test_central_upright,test_central_insert,test_central_g4_replay}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```

2026-12-16 录制与放盒测试 125 项、插管测试 165 项全部通过，跳过 0 项。测试覆盖 A 从 0、4.06、10 mm 开度启动和反馈过期停止，也模拟了 B 在非零关节姿态下点选启动、预览退出和回零中断。实机检查仅做预检和静止联录，未执行抓放。

```bash
.venv/bin/python -m pytest -q --tb=short -rs scripts/test_record_real.py projects/box_transfer/test/{test_placement_validation,test_baseline_trials,test_expert_stop,test_expert_capture,test_placement_session,test_piper_can}.py
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_slot_approach,test_central_auto,test_central_hover,test_central_insert,test_central_upright}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```

2026-12-16 机械臂 A 低位松爪后取消 0.1 N 抬升前判定。保留开度、位姿、反馈有效性检查及力数据记录。即使有残余接触也可能抬升，张爪抬升到位后的接触力检查和按压后的空爪复位检查仍生效。22:01 的 5 条松爪记录离线回放通过。以下测试通过 144 项，跳过 0 项。G4 → E4 离线预检通过，未连接实机。

```bash
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_central_auto,test_central_insert,test_central_five,test_central_pick_evidence}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```

2026-12-16 机械臂 A 抓取视觉伺服的目标高度和姿态与初始参考位姿比较时，沿用规划前后停稳检查的 0.15 mm 和 0.002 rad 容差。XY 步长及行程上限不变。越界报告在 `failure.details` 记录判定项、差值、上限、参考位姿、目标和规划前反馈。22:09 录制未保存精确参考位姿，离线分别使用伺服开始前 50 ms 内的 5 条相邻反馈作为候选参考。旧判定有 4 条被拒，新判定 5 条均通过，首步 EAIK 求解成功。以下测试通过 231 项，跳过 0 项。G4 → E4 离线预检通过，未连接实机。

```bash
scripts/python.sh V4 -m pytest -q --tb=short -rs test/{test_grasp_pd_servo,test_eaik_servo,test_periodic_lk_alignment_script,test_central_grasp,test_observation2_cycle}.py
.venv/bin/python scripts/record_real.py A --slots G4 E4
```
