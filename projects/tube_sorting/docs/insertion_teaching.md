# 插入纠偏采集

[操作指南](../START_HERE.md) · 本页命令从 `projects/tube_sorting/` 执行。标定数据、实验报告和部分诊断工具仅在本机保存，路径相对于该目录。

一次视觉对准、一次装管，默认采集5轮“随机XY偏移试插→参考位置恢复试插”。
保存原始相机图像、六轴力矩和实际位姿，并按每轮确认的成功位置生成ΔX/ΔY标签。

## 运行

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --rounds 5 --check-only
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --rounds 5 --execute
```

`--check-only`不连接硬件；`--execute`会运动和操作夹爪。先确认空槽、夹持长度、220mm悬空高度与急停。
`--rounds 1`可先测试一轮，`--rounds 10`采10轮。Piper X/v189/can0与腕部D435由一个进程独占。

批量配对的正式试插使用 J2 电流斜率和夹爪反馈累计偏移，任一路首次触发即停车并请求关节保持。
确认保持后退回法兰 220 mm。偏移试插随后回参考 XY，参考或恢复试插受阻时转入人工微调。
批量使用与独立信号测试相同的第 2 组 MoveJ 协议，主机名义 5 mm/s、25 Hz 规划、约 1 mm 响应推进步距和控制器速度 1%。
实际选用的检测器和下降参数记录在 `preflight.insertion_descent`，首次触发及来源保存在每次的 `signal_test_detection.json`。

## 整组原始数据

命令行示教和 GUI「随机连续纠偏」共用腕部相机与 CAN 反馈记录器。一次装管的
`raw_capture/` 从视觉对准前开始连续记录，贯穿下降基线、每次试插、停住、回撤和 XY 修正，
直到流程结束。每次试插仍有独立的 `attempts/attempt_NNN/samples.csv`、
`events.jsonl` 和 `metadata.json`。命令行示教执行其原有的人工确认、松爪和返回动作。

GUI 的记录继续覆盖松爪、抬升、按压前正确槽位确认、一次下压、撤离和腕部复检。
槽位由操作者通过腕部图像确认，投影十字用于指示目标。若选择错槽或看不清，跳过按压。
最终判定可选已落座、偏高、错槽或倾倒、看不清。两次复核记录保存在
`placement_press/pre_press/` 和 `placement_press/final_inspection/`，包含原始帧、
图像时间、与图像配对的实测法兰位姿和目标投影。最终占用复核另有独立结果。

- `manifest.json` 记录相机内参、畸变、手眼外参、目标槽、来源槽、软件版本和采集状态。
- `images.jsonl` 索引腕部原始 PNG，记录设备帧号、时间戳、曝光、增益、帧号间隔和与反馈的配对时差。相机已提供对齐深度时，原始米制深度随帧保存。
- `telemetry.jsonl` 与 `motors.csv` 保存法兰、关节、夹爪和六轴带符号电流，配置默认约 100 Hz。源时间戳和新鲜度位于逐行反馈中。相机和动作事件共享主机单调时钟。
- `events.jsonl` 保存动作阶段与目标，试插目录记录检测、停止和到位细节。按压执行结果、行程和腕部判定见 `placement_press/result.json`。
- GUI 的 `episodeN/training/manifest.json` 指向原始会话和连续记录，`samples.jsonl` 与 `pairs.jsonl` 仍用于派生训练。试插结束前的检测结果和松爪后的槽位、按压、最终落座判定分开保存。

在 `config/observation2_cycle.yaml` 把 `insertion_capture_mode` 设为 `routine` 可采正常试插；
自然受阻会加入本组的人工恢复记录。设为 `induced_offset` 可采随机偏移与恢复。
首轮可用 `insertion_capture_target_slot: J5` 固定目标槽，留空时从满足占用条件的槽中随机选取。
原始轮次路径见 `experiments/insertion_training/episodeN/run_status.json`。

## 独立采10次正常与10次受阻力矩

这与“5轮噪声/恢复配对”是两个模式。独立力矩模式不自动加噪声，不生成纠偏训练标签；
类别由操作者当场确认，默认每类10次；两类均采用下降对比第2组的预规划EAIK+MoveJ响应推进，
主机5mm/s、约1mm目标步距、控制器限速1%。仍由原相机做最初视觉对准。
推荐一次装管连续采两组：先10次正常，再10次受阻，中间保持夹持，在220mm调整XY，不回观察位取管。

```bash
# 一次装管，正常10次 + 受阻10次，共20次
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition both --trials 10 --execute
```

将`--execute`换成`--check-only`只检查，不连接设备。
只测一类时，将`both`换成`normal`（正常）或`blocked`（受阻）；每次独立启动都会先做空爪视觉对准和装管。
`--trials`始终是每类确认次数；不符合类别的片段保留，但不占次数。
`--descent-speed-percent 1..10`可显式覆盖控制器速度上限，当前缺省1%。
独立力矩采集固定选择第2组控制参数，覆盖内存中的`vertical_movej`为5mm/s、25Hz内部规划；
25Hz规划点用于选择约1mm发令目标，不是每秒发送25条命令。匀速段名义发令间隔约0.20秒，
每条指令产生实际运动响应后才继续，不逐点等待完全到位。实际速度以反馈为准。
原配置文件、GUI及非`--torque-condition`的示教模式保留原参数。
正常与受阻必须使用相同轨迹参数、控制器限速、姿态、夹持长度；不同控制参数分别标定。

连续采两组的操作：

1. 视觉对准F6、回观察位，装管后Enter闭爪，程序运到目标上方，再到220mm。
2. **正常组**：在220mm微调到正确XY，Enter记录2秒基线后下降到200mm；确认实际正常插入后Enter保存。
3. **受阻组**：正常组确认满10次后，程序退220mm，提示进入受阻组。在这里用WASD设置一个会造成未对准的XY，
   Enter开始下降；**看到实际受阻就按Enter停止**，
   再按Enter确认本次确实受阻并保存。自动力矩报警仅记录，不截断下降，也不作为类别真值。
4. 不符合所选类别/不确定，用`r+Enter`不计数重试，原始片段仍保留；正常组提前停止不计入正常次数。
5. 每次确认/重试后竖直退220mm，继续下一次；试管中途保持夹持。两组各确认满10次后才升250mm回观察位，
   **扶稳试管、Enter张爪取出**。q+Enter可保持夹持结束。单类模式在该类采满后返回。

下降中`q+Enter`停止保持并结束任务；连续3秒没有0.05mm有效下降、反馈/相机故障仍停止保持，不自动重试。
当前模式依赖人工观察和Enter及时停止，不能在无人看管下对受阻点持续下降。

```text
experiments/insertion_torque/both/时间戳/    # 单类启动则为normal/或blocked/
  session.json / confirmed_trials.json
  attempts/attempt_001/
    samples.csv                 # J1..J6力矩/电流/速度、关节角、实际法兰Z、时间戳及检测特征
    events.jsonl / metadata.json / labels.json
    recording/                  # 同步原始图像、机器人状态
```

CSV六轴列为`joint1_torque_nm`至`joint6_torque_nm`，请求100Hz，并保留每轴源时间戳与重复反馈标记。
原始记录止于停止/终点，抬升与等待确认不写进该CSV；`confirmed_trials.json`列出确认类别、类内编号及CSV路径，
并分别统计normal和blocked的确认次数。两组共用同一时间戳目录，不用人工按尝试编号区分类别。
自动报警、人工停止和最终类别分别保存，不自动把“报警”当作“受阻”，也不把“未报警”当作“正常”。

### 装管验证MoveJ与反馈诊断

以下2mm/s、0.5mm领先的说明属于原非力矩示教控制。
当前`--torque-condition`模式采用上方第2组方案，无固定0.5mm领先门限；
同次装管的250→220mm无接触校准和220→200mm试插共用1mm/5mm/s/1%配置。
终点仍要求200±0.2mm且稳定0.3秒，保留3秒无Z进展、250ms反馈时效及其他运动保护。

原命令直接使用新的下降方式，无新增按键。首次250→220mm无接触校准、220→200mm试插均用
EAIK连续MoveJ；通用GUI和其他独立力矩脚本保持原控制方式。220mm以上运输与试插后的抬升沿用原流程。
下降前离线求解整条轨迹，固定接受时的实际XY/竖直姿态，检查关节限位、解连续性及段间路径。
基线结束后发令前复核实测起点，位置偏差须≤0.1mm，姿态偏差须≤0.005rad。
约10Hz发送绝对关节目标（匀速段约0.2mm间距），运行时50Hz检查反馈，起止各用最多0.5秒平滑加减速、中段匀速，最大2mm/s；中间点不逐点停稳。
名义30mm下降约15.5秒；控制周期扣除读取/发送耗时，超期不积压指令，按实耗时间选择已检查的目标。
目标最多领先实测Z 0.5mm，跟随滞后就暂停推进，不跳点或倍增补偿。
实际XY偏离本轮轴线超过0.1mm、姿态超限、反馈过期等会停止本轮。
终点须在200±0.2mm且有0.3秒新鲜稳定反馈，不能再用原2mm位置容差提前当作到位。
`descent_plan.json`保存全部计划关节目标和时间；`metadata.json`记录`eaik_vertical_movej_v2`、协议及执行统计。
统计含首条实际发送时刻、末次目标Z、计划索引和实际Z，便于区分“小目标未产生响应”和反馈中断。
这些是待装管实测的参数与验收要求，离线通过不证明实机平稳或精度达标。

`feedback_start.json`保存启动反馈状态。异常时`feedback_diagnostics.json`保存第一时间的各源时间戳/年龄、
SDK通信异常、线程状态和CAN收发/错误计数；250ms反馈保护保持不变，不自动重连或继续运动。
保持请求失败会单独记录，不能把“程序结束”当成“已确认保持”。历史数据不会改写。

20261116_004156_397573起步失败的原因：旧v1整段五次曲线缓慢起步，加上发送后固定等待，
3秒只发73个目标、累计请求下降0.03909mm，实际Z停在249.859mm，触发0.05mm无进展保护。
v2改为短起步和正确周期计时；无进展计时从首条实际MoveJ发送开始，初始化3秒未发出指令则单独报初始化超时。
进入自动接近校准前清理运输阶段积压按键，并提示“无需Enter；Enter/q仅停止”。人工停止按中断结束，
真正无进展直接显示具体原因，不再统一显示阈值校准失败。3秒进展、0.5mm领先和250ms反馈保护保留。

### 新数据离线标定

正常与受阻各采完后，传入包含`session.json`的**本次目录**：

```bash
../../scripts/python.sh V4 scripts/calibrate_insertion_obstruction.py /绝对路径/本次采集目录
```

第2组接入验证：`test_insertion_movej.py`、`test_insertion_torque_collection.py`、
`test_insertion_teaching.py`、`test_torque_experiment.py`、`test_insertion_calibration.py`、
`test_placement_recording.py`及`test_vertical_comparison.py`共260项通过，无跳过；
F6正常/受阻各10次的离线检查通过，`hardware_operated=false`。未执行实机采集。

只使用人工确认且完成的同协议MoveJ片段；未确认、故障、旧MoveL及旧v1 MoveJ数据会列出排除原因。
多次同配置采集可在命令中依次提供目录；不同控制/检测协议禁止混合标定。
当前协议另记录`movej_control.profile=comparison_movej_ik_v1`、响应策略、1mm步距和速度参数；
不能把原2mm/s小步定时控制或其他对比方案的数据与当前采集混合，也不能直接加载其阈值。
使用记录的J3特征与源时间戳，按现有实际下降门控、80ms持续和停顿规则回放，
选择各特征在正常组回放不触发的最低候选阈值，再报告受阻组触发/漏检次数。
这是标定集回放结果，不是独立验证准确率；若两类分不开，会如实报告漏检，不强行认定标定成功。
报告写入新目录`experiments/obstruction_calibration/时间戳/calibration.json`，不改原数据或默认配置。

下一次用同控制参数验证候选阈值时，显式追加：

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition both --trials 2 --execute \
  --obstruction-calibration /绝对路径/标定目录/calibration.json
```

仍由人工观察受阻并Enter停止；新阈值只影响报警记录。加载时严格校验控制方法、速度、机器人配置和特征协议。
每次装管仍新采上方无接触力矩均值，不沿用旧装管的运动先验。

## 完整操作

1. **装管**：视觉对准、回观察位后，装入试管并将手移开。按Enter闭爪，程序自动前往参考XY试插，不再到220mm后多等一次Enter。
2. **验证参考位置**：从220mm下降到200mm；确认实际落座后Enter继续，保持夹持。
3. **采集每一轮**：程序在220mm加随机偏移试插，退回220mm后恢复参考XY并再次试插。噪声试插无需按键；恢复到终点时，**当场确认落座，Enter继续下一轮**。
4. **遇到异常**：参考或恢复试插触发双通道报警，先停止再退220mm；WASD微调、Enter再插。到终点却实际没落座时，用`r+Enter`退回220mm重试。
5. **完成**：最后一轮恢复到终点，提示“Enter确认落座，松爪并返回观察位”。这一次确认后直接收尾，**没有最后整批追认菜单**。

默认5轮；正常情况下共7次Enter：装管1次、首次参考落座1次、每轮恢复落座各1次。异常手调的试插另按Enter。

| 状态 | 按键 |
|---|---|
| 装管 | Enter闭爪并开始参考验证；q+Enter取消 |
| 220mm人工微调 | W/S=X+/−，A/D=Y+/−；方向键同义；+/-改步长；Enter插入；Q保持结束 |
| 参考/恢复试插到终点 | Enter确认落座并执行提示中的下一步；r+Enter退回220mm重试；q+Enter保持结束 |
| 自动下降/基线记录中 | Enter或q+Enter停止并保持、结束任务；不提供额外接触标注菜单 |

**所有孔位附近的XY调整都在接近或退回220mm后进行**，人工微调、加随机偏移和回参考XY使用当下实测高度。
噪声试插受阻或到终点后退220mm，再在这里回参考XY；参考/恢复受阻同样退220mm等待手调。
250mm只用于往返观察位的运输和最终退出。人工微调、自动加噪声与回参考XY均使用EAIK＋MoveJ小步控制，
每条位移指令最高1mm；手动按键只执行一次，记录实际位移和残差，不自动追赶或倍增补偿。
手动模式中的0.1mm名义目标误差只作为显示信息，Enter接受当前实测XY。
批量随机偏移默认从3–4mm抽取目标。实测半径进入3–4mm、距随机目标≤1.0mm且停稳后，直接用实测XY试插。
该范围使用1mm分步，最多发送6条XY指令。用完步数仍在范围外时停止采集，下降前复核实测半径。采集保留指令偏移和实测偏移。
自动回参考XY距目标≤0.5mm且停稳后，用实测XY试插，到终点后由操作者确认落座。
XY调整与试插起点复核采用实测Z，取消对名义220mm的高度容差比较。自动平移保持实测RPY，人工微调使用参考姿态。
发送前采样检查MoveJ关节插值（含起点、中点、终点）：相对实测起始平面的高度偏差不得超过0.1mm，
姿态偏差沿用0.02rad限制；路径准备后再次核对实际位姿，发生位置变化则不发送。
每次发送后观察新鲜反馈：XY位移达到0.1mm即进入0.3秒位置稳定检查（窗口半径0.1mm），
丢弃启动前静止样本，不再固定等满1.5秒；未检测到有效位移时，才等待1.5秒响应期限后判断。
已响应但仍在移动时继续等待稳定，单次等待上限5秒。手动每按一次键有独立运动预算，不累计追赶剩余误差。
普通小步无响应时，替换为新鲜实测关节位置保持，再验证0.3秒位置稳定，返回键盘提示可调整步长；
该情况不会终止整批采集。保持失败、持续运动、通信/图像/记录故障仍结束任务，禁止继续下降。
运动期间输入的按键会丢弃，请在“已停稳”提示后再按WASD或Enter，避免排队移动或意外试插。
手动`xy_position*.json`记录请求位置、实际位置、实测位移、目标残差、是否响应及保持结果；
`xy_steps.json`不再把“运动完成”一律记成“名义目标到位”。
自动换点仍使用15秒校正预算；准备和发送前核对剩余时间，至少预留1.5秒响应＋0.3秒稳定检查。
所有微调过程中夹爪保持闭合，Enter只确认当前实测XY并开始试插。

每轮当场确认的恢复位置只给本轮生成成功标签。自动到位的小偏差不会逐轮累积到下次参考指令；
只有人工纠正后的确认位置才更新后续参考。中途Q结束，之前已确认的轮次仍可利用，未确认轮次保留原始数据。
噪声试插没报警到终点也不强行标成失败；到终点仍需人工确认才能作为成功恢复数据。
5轮含10次配对试插，另加最初参考验证及异常重试。空爪视觉记录只复用XY/姿态，不回放约193mm处的关节角。

试管滑动、重新夹持或槽架移动时，结束当前任务并重新建档。
Ctrl+C、反馈/相机/记录故障、检测不可用或下降无进展时，停止保持，不继续自动动作。
结束时终端只显示状态、已确认轮数、试插次数和输出路径；完整信息在`session.json`。

### 复用视觉对准记录

槽架、相机、工具均未改变时，可指定同槽位历史视觉记录以跳过视觉对准：

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --check-only \
  --aligned-pose /绝对路径/上一任务/preparation/aligned_pose.json
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --execute \
  --aligned-pose /绝对路径/上一任务/preparation/aligned_pose.json
```

脚本检查槽号、配置、姿态、关节限位、开度与零SDK偏移；场景是否改变由操作者确认。
记录仅用于接近，每次装管仍需首次带管参考验证，不能用另一装管任务的成功位置给本次数据配对。

## 参数与检测

配置：`config/insertion_teaching.yaml`；所有Z都是基座系**法兰高度**，SDK工具偏移为零。

| 参数 | 默认 | 含义 |
|---|---:|---|
| safe_flange_z_m | 0.250m | 往返观察位的运输/退出高位；不在此调整XY |
| xy_adjust_flange_z_m | 0.220m | 微调、正式试插起点与受阻退回位置；须保证管底悬空 |
| end_flange_z_m | 0.200m | 正式试插终点；仅到终点不能证明落座 |
| xy_step_mm / xy_max_step_mm | 0.5 / 1mm | 初始XY步长和最大步长；最低0.1mm |
| xy_tolerance_mm | 0.1mm | 兼容配置字段；手动残差仅显示，Enter接受当前实测XY |
| 自动XY到位容差 | 随机试插1.0mm，回参考位0.5mm | 停稳后按实际XY到目标的距离验收；批量随机点另查实测半径 |
| XY响应期限 / 停稳窗口 | 1.5 / 0.3s | 已响应则直接检查稳定；未响应才等到期限，不再每条固定等待1.5s |
| confirm_each_xy_step | false | 兼容旧补偿流程；手动单步不使用此项，不增加确认菜单 |
| transit / placement_servo / xy / descent / lift_speed_percent | 30 / 20 / 3 / 10 / 10% | SDK速度比例；运输与伺服采用主GUI默认值 |
| loading / grip / release_width_m | 0.015 / 0.007 / 0.030m | 装管、夹持、释放开度 |
| baseline_seconds | 2s | 记录下降前原始力矩供训练使用；不把静止力矩带入运动检测窗口 |
| telemetry_hz / observation_window_s | 100Hz / 0.8s | 请求采样率、训练输入的过去力矩窗口 |
| vertical_movej.rate_hz / speed_mm_s | 批量 25Hz / 5mm/s，单次恢复 10Hz / 2mm/s | 插入与接近校准的 MoveJ 规划频率、轨迹最大速度 |
| vertical_movej.acceleration_s | 0.5s | 起止加减速段时长；中间匀速，短行程自动缩短加减速段 |
| vertical_movej.maximum_lead_mm | 0.5mm | 目标允许领先实际下降的距离，滞后则暂停推进 |
| vertical_movej.xy_tolerance_mm / z_tolerance_mm | 0.1 / 0.2mm | 实际XY路径偏差上限、最终Z到位容差 |
| batch.enabled / rounds | true / 5 | 开关、轮数；`--rounds`覆盖轮数 |
| initial_xy_noise.min_radius_mm / max_radius_mm | 3 / 4mm | 在圆环内按面积均匀取随机偏移；不保证每次受阻 |
| initial_xy_noise.seed | null | 自动生成；指定非负整数可复现指令偏移 |
| session_timeout_s | 1800s | 全任务预算，含人工等待 |
| arm.place_approach_timeout_s（机器人配置） | 3s | 插入采集的连续无Z进展停止预算；最小进展沿用0.05mm |

装管到达250mm后，先用新鲜法兰反馈确认连续1秒位置波动≤0.1mm，再读取实际位姿作为下降起点。
停稳检查最多等待5秒。首次250→220mm接近时，记录240～220mm无接触下降力矩，计算原有阈值与J3运动均值。
正式试插在**首次实测向下运动**时，用这个运动均值初始化窗口/EWMA滤波状态，再消费真实力矩。
这样比较的是运动工况，避免把220mm静止转下降的正常力矩变化当成受阻；不通过调高阈值或等待0.8秒解决误报。
该均值只作为滤波先验，原始传感器数据、图像及训练力矩均不修改，也不添加合成传感器帧。
人工重试复用同次装管的上方校准，记录原文件路径与哈希；220mm以下数据不用于重新校准。
本批次后续都在220mm调整并复用该无接触段。缺少阈值或运动参考时不执行正式试插。

J3 窗口差、快慢 EWMA 差和本次装夹的无接触校准仍用于记录与诊断。批量正式试插由 J2 和夹爪双通道触发受阻停车。
批量到达终点时检查两个通道是否都完成过预热，参考和恢复试插仍由操作者当场按 Enter 确认实际落座。
另有独立无进展保护：从下降命令开始，连续3秒没有累计至少0.05mm的实测下降就停止保持、结束任务。
该保护沿用机器人配置的接近超时与原有最小Z运动量；它不标记实物受阻，不自动退让或尝试下一点。
220mm是否悬空取决于夹持长度，不能只凭法兰高度推断。
手动单步检查1mm位移指令上限、30mm中心范围、姿态、夹爪和反馈时效，以实际位置作为采集依据。
自动换点保留1mm单步、20mm累计校正、30mm中心范围与15秒运动预算。
相机保持 640×480@30 FPS 原始无损 PNG。纠偏采集在等待装管、人工微调和复核时也连续保存。
力矩按各关节真实源时间保存。

## 自动生成纠偏数据

每次任务结束，关闭记录和设备后自动生成`training/`，原始数据全部保留：

```text
experiments/insertion_teaching/北京时间/
  session.json / events.jsonl
  preparation/aligned_pose.json ...
  batch_plan.json                # 批次seed、各轮噪声、实际偏移、尝试配对及当场确认状态
  references/attempt_XXX.json     # 人工确认的参考插入位姿，保留各轮版本
  raw_capture/                    # 同一时间轴的原始画面、反馈和动作事件
    images/ / images.jsonl / telemetry.jsonl / motors.csv / events.jsonl / manifest.json
  attempts/attempt_001/ ...       # 调整、下降、停止、退让的原始证据
    metadata.json / labels.json
    samples.csv / obstruction_detection.json / xy_steps.json ...
    approach_calibration/         # 首次250→220mm记录、阈值与运动参考；后续试插引用原文件
      samples.csv / metadata.json / obstruction_detection.json ...
    events.jsonl                  # 本次下降、检测和停止事件
  successful_pose.json            # 最后一轮当场确认后的参考位姿
  training/
    manifest.json / reference.json
    reference_image.png           # 有合适帧时保存，仅供核对，不作为模型输入
    samples.jsonl                 # 全部具有试插观测的候选样本
    regression.jsonl              # 可用于纠偏回归的样本
    success.jsonl                 # 人工确认成功、输入完整的已对准样本
    pairs.jsonl                   # 每轮噪声样本与恢复样本ID，以及是否形成有效训练对
    unlabeled.jsonl               # 无成功参考或观测不合格的样本
    observations/attempt_001/
      precontact.png / image.png / observation.json
      precontact_rgb.png / precontact_mask.png
      contact_rgb.png / contact_mask.png
```

槽口图像在设备关闭后导出。空爪最后一次通过确认的画面提供槽口参考，下沿和两侧用当次检测结果，上沿由槽口尺寸补全。
每张试插图用自己的配对法兰位姿粗投影，再用周围格栅做 ECC 配准。输出 `192×256 px` 的原色裁图和同尺寸二值掩码，
掩码白色区域表示完整目标槽口。`input.slot_image` 和 `input.precontact.slot_image` 保存坐标、配准结果及相对文件路径。
参考、配对反馈或配准不可用时，状态记为 `unavailable`。含两张配准图的训练样本可用 `slot_views_valid=true` 筛选。
使用 `--aligned-pose` 复用对准位时，原对准记录应保留配套的空爪图与槽沿检测目录。独立信号或力矩诊断导出到 `slot_images/`，
试次仍使用原人工类别，方向纠偏标签来自配对示教。

批量导出为`schema_version=3`，保留历史单次采集兼容。每次试插自动选取两个时刻：

- **下降前**：取220mm接受当前XY时的实际反馈与此前最近的图像；自动试插自动接受，人工纠正由Enter接受，
  存入`input.precontact`，包括它自己的关节角、法兰位姿、源时间与图像年龄。
  历史数据没有这种接受记录时，仍取250mm基线结束前的反馈与对应基线图像。
  新接受记录无效时会排除对应监督，不偷偷用其他阶段替换；“接触前”表示正式试插前阶段，不额外推断接触真值。
  250→220mm校准接近的终点不作为失败试插样本，随机初始偏移也不能代替最终成功位置作为ΔXY标签。
- **受阻/终点**：自动受阻的首次触发行，或到终点/停止的最后一行，均在抬升前。
  保留该时刻之前最近的图像、过去0.8秒六轴力矩、重复反馈标记及实际关节/法兰位姿。

两张图像路径分别为`input.precontact.image.path`、`input.image.path`，均相对于本次导出根目录。
缺少下降前基线或对应图片的历史数据会保留并说明原因，不拿抬升后、其他尝试或最终成功的图片补作失败输入。

若A、B试插未成功、C经人工确认成功，则自动计算：

```text
A的输入 → [X_C-X_A, Y_C-Y_A]
B的输入 → [X_C-X_B, Y_C-Y_B]
```

批量模式按每轮自己的恢复参考配对：第1轮噪声→第1轮已确认恢复位置，第2轮噪声→第2轮已确认恢复位置。
若本轮恢复仍受阻而人工纠正到C，本轮噪声、受阻恢复和未成功的人工尝试均可配到C；
后续轮次重新以C为参考。所有轮次仍属于一次装管任务的同一个`group_id`，不能拆到训练和验证两侧。

使用实际反馈、基座坐标、单位米，Z不计入纠偏标签。成功位置取终点人工Enter确认后、松爪前的实际位姿，
独立检查该快照的关节/法兰/夹爪反馈时间；不要求之后的返回记录完整才能使用这个参考。
首次验证、当场人工确认的自动恢复及手调恢复均导出到`success.jsonl`，其输入取本次终点前的两帧/力矩，`physical_success=true`、
`success_valid=true`，用于学习已对准状态；不混进失败纠偏回归，不强行填`ΔXY=[0,0]`。
`reference_image.png`仍只供核对，不作为失败样本的输入。
整次任务未成功时仍保存输入，`delta_xy_m=null`、`regression_valid=false`，**不会填成[0,0]**。
中途结束时，未当场确认的轮次不生成纠偏监督；此前已确认的参考和轮次仍可保留为有效数据。历史整批追认任务按其原始标签兼容导出。
有效性按训练实际需要的两张图片、各自位姿、接触前0.8秒力矩窗口及成功参考分别检查。
等待或返回阶段的无效反馈不再一并排除完整训练片段；完整记录的状态仍保存在`raw_recording_diagnostics`。
所需窗口内缺图、图像/反馈过期、力矩历史不足或时间断档、夹持开度变化等仍会排除对应监督，
并在`invalid_reasons`解释。运行中的反馈、记录和相机故障停止保护不变。
因此成功那次图片损坏可能使其不进入`success.jsonl`，但独立有效的松爪前成功位姿仍可给此前完整的失败输入配对。
自动报警或人工r只表示请求退让/重试，`physical_success`仍为空，不直接作为实际受阻/失败的分类真值。
历史任务中明确人工失败的标签会保留，可另用于辅助分类；没有真值的样本可后续人工补标或用于无监督表征学习。

### 离线重新导出或合并

只读原始任务，新建导出目录，不会更新历史原始标签：

```bash
../../scripts/python.sh V4 scripts/export_insertion_dataset.py \
  experiments/insertion_teaching
```

也可传一个任务目录，或多个任务目录；`--output`指定尚不存在的新目录。
默认生成新的`experiments/insertion_datasets/北京时间/`，含`regression.jsonl`、`success.jsonl`、`pairs.jsonl`、`unlabeled.jsonl`及对应快照。
同一原始任务不能在一次合并中重复导入。

## 如何训练

训练入口读取`regression.jsonl`中`regression_valid=true`的记录：

- 输入：`input.precontact.image.path`、`input.image.path`、`input.torque_history`，
  以及两个时刻各自的`flange_pose_m_rad`和`joint_rad`。
- 目标：`delta_xy_m`两个有符号数；图像编码器与力矩/位姿编码器融合后做二维回归。
- 根据实际源时间和`new_feedback_mask`处理重复/不均匀采样；窗口含左边界前驱样本，便于因果重采样。
- 按`group_id`划分训练/验证，不能把共享成功终点的尝试拆到两边；归一化只用训练组拟合。
- 不把`reference.json`、成功图像、成功坐标、样本编号或结果标签喂给输入编码器。
- `unlabeled.jsonl`不参与纠偏量监督损失；不确定结果也不能直接当作负类。
- `success.jsonl`用于学习已对准状态的正样本；需要训练二分类时，还须有人工明确确认的未成功负样本，
  不能直接把自动报警或`r`变成负类。成功状态识别与失败纠偏回归分别使用对应标签。

当前实现采集与训练样本导出，没有自动训练或部署模型。模型能否从这些输入推断方向、大小仍需独立数据验证。
部署应先抬升，再向“输入时XY+预测ΔXY”的目标移动，再次试插；原反馈保护与受阻检测继续生效。

## 离线测试

```bash
../../scripts/python.sh V4 -m pytest \
  test/test_insertion_movej.py test/test_feedback_diagnostics.py \
  test/test_insertion_calibration.py \
  test/test_insertion_manual_xy.py test/test_insertion_teaching.py \
  test/test_insertion_torque_collection.py test/test_insertion_dataset.py \
  test/test_placement_recording.py test/test_torque_experiment.py \
  test/test_obstruction_monitor.py test/test_torque_test.py \
  test/test_cross_xy_positioning.py test/test_adjustment_test.py \
  test/test_torque_collection.py test/test_torque_xy_cross.py \
  test/test_self_torque_features.py test/test_eaik_servo.py \
  test/test_placement_servo.py test/test_grasp_pd_servo.py \
  test/test_v16_fast_grasp_servo.py test/test_hardware_contract.py \
  test/test_servo_response_wait.py -q
```

本次MoveJ装管采集、反馈诊断、离线标定及相关回归验证：503 passed，无跳过（17.87s）。
新增真实EAIK竖直路径、停稳验收、未到终点禁止计成功、跟随滞后限制、Enter取消、反馈故障、
第一时间诊断留存、正常尖峰/受阻持续变化回放、旧MoveL排除和标定协议匹配测试。
v2新增短加速起步、15ms/60ms发送耗时、带死区起步、首条实际指令计时、未发指令初始化超时、
进入校准前清键、人工中断和无进展分别报告、旧v1数据排除测试。
`F6 --check-only`及`F6 --torque-condition both --trials 2 --check-only`均通过，未操作硬件。
用20261116_004156_397573的失败起始位姿离线规划v2轨迹，772个目标，名义时长由27.9928秒变为15.4295秒，
0.25秒的请求位移为0.09375mm，最大名义XY误差约0.00355mm；仅验证运动学模型，不证明实机跟随精度。
包括名义0.5mm实走0.375mm、残差0.125mm时只发送一次位移指令，普通无响应保持后返回，
保持失败/IK失败/反馈过期/持续运动时禁止继续，运动期间按键清除，以及Enter采用实测XY和实测位移记录。
1mm单步指令和30mm中心范围仍受检查；自动换点的0.1mm验收、按响应等待、发送前预算检查及两组数据保留也通过。
使用20261115_174506_141855报错前的真实关节/法兰反馈离线检查X/Y方向±0.5、±1mm共8条名义路径，
最大高度偏差约0.001522mm，均通过0.1mm路径高度与0.02rad姿态限制。
结果见离线路径检查（`output/insertion_teaching_analysis/xy_movej_20261115_180722_719635/path_check.json`）；
这只验证名义运动学路径，未连接硬件，不能证明实际响应或下降平顺程度。
以下四种配置检查均通过，`hardware_operated=false`：

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --rounds 5 --check-only
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition normal --trials 10 --check-only
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition blocked --trials 10 --check-only
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition both --trials 10 --check-only
```
测试使用假硬件和合成图像/反馈，未连接CAN或相机。
对20261115_004727_379099的7段已有起步记录进行离线回放，原7次报警在新方法下均未重现；
以下历史MoveL回放仅作存档，不用于本次MoveJ阈值标定。
原记录止于起步0.26～0.36秒，不能据此推断后续完整下降表现或检测准确率。

完整复查见本次分析报告（`output/insertion_teaching_analysis/workflow_detection_20261115_011716/analysis.md`）：
包含旧7次起步误报、14组历史连续下降回放、停止调用时延及证据限制。
旧连续下降记录中，8组标注无阻有2组报警，6组标注有阻均报警；没有接触时刻真值，也不是本程序停稳再启动的实机验证。


### 全程电机记录

采集命令不变。纠偏采集的 `raw_capture/motors.csv` 与同目录 `telemetry.jsonl` 逐行对应，
覆盖装管开合爪、运输、XY微调、下降、等待确认及退让。历史分段采集和独立力矩诊断的反馈保存在各段 `recording/`。
请求采样 100 Hz，实际频率见对应 `manifest.json`。每轴保留源时间戳和重复反馈标志，
采样频率不代表设备每次都提供新反馈。

- 六个关节：`joint1_` 到 `joint6_` 下的 `motor_position_rad`、`velocity_rad_s`、
  `current_a`、`torque_nm`。电机位置来自高速电机反馈，区别于 `samples.csv` 原有的
  `jointN_position_rad`（独立关节角反馈）；力矩为SDK电流换算估计。
- 夹爪：真实反馈记录为 `gripper_width_m`、`gripper_force_n`、模式及源时间戳。
  当前AGX协议0x2A8没有原始电机角度、速度、电流、力矩字段，四项
  `gripper_motor_*` 因此在CSV留空、JSON为null，`gripper_motor_feedback_available=false`。
  不将夹持力当成电机力矩，也不将缺失值填0。要获得这些原始量需要厂家提供固件/协议支持。
- 下降段 `samples.csv` 同步增加六轴电机位置和上述夹爪可用性字段。
  `manifest.json` / 尝试 `metadata.json` 的 `motor_telemetry_contract` 说明字段及限制。
  新记录为增量格式，不改写历史数据。


本次电机字段修改离线验证：155 passed，无跳过，未连接硬件。

```bash
../../scripts/python.sh V4 -m pytest test/test_placement_recording.py test/test_torque_test.py test/test_torque_experiment.py test/test_insertion_torque_collection.py test/test_insertion_dataset.py test/test_insertion_calibration.py -q
```


夹爪开度 `gripper_width_m`（米）、夹持力 `gripper_force_n`（牛顿）持续保留。
全阶段 `motors.csv` 与下降段 `samples.csv` 均包含模式、`gripper_status_code`、
使能 `gripper_enabled`、回零 `gripper_homed` 及欠压、过流、过温、传感器和驱动故障位。
状态位1表示该标志置位，0表示未置位；没有反馈时留空，不视为正常。
`telemetry.jsonl` 同时保留完整原始夹爪状态及时间戳。采集动作和运行命令不变。


夹爪状态字段验证（未操作硬件）：

```bash
../../scripts/python.sh V4 -m pytest test/test_placement_recording.py test/test_torque_experiment.py test/test_torque_test.py test/test_insertion_torque_collection.py -q
```


本次加大下降目标点间距：`vertical_movej.rate_hz=10`，最大速度仍为2mm/s，
匀速段相邻Z目标约0.2mm；起止加减速段间距更小。执行器继续以50Hz检查反馈，
只在轨迹推进到下一目标时发送新指令，不逐段停稳。0.1mm横向保护、0.5mm领先上限均保留。
此改动需悬空实测验证，不能保证消除先前横向偏移；不同发送频率的数据不能混合标定。


### 当前XY偏移诊断采集

当前配置 `vertical_movej.enforce_xy_feedback_limit: false`：实测XY偏差超过0.1mm时
只提示并记录，不再据此中断下降。名义规划路径的XY检查保持启用；反馈过期、姿态偏差、
高度范围、关节限位、无下降进展及人工停止仍有效。发送方式仍为按时间连续更新目标，
最大2mm/s、10Hz目标更新，匀速目标间距约0.2mm，并未改为逐点到位后再发送。
首次250→220mm接近校准及220→200mm试插均使用此设置。

`approach_calibration/samples.csv`、`raw_capture/motors.csv` / `telemetry.jsonl`
保留关节目标、实际关节及法兰反馈（关节目标在JSONL的target字段，CSV为实际反馈）。
`metadata.json` 内 `movej_execution` 新增首次XY越线时刻/实际关节角/法兰位姿、
最大实测XY偏差和门限开关，配合 `descent_plan.json` 的目标时序做离线对比。
恢复自动停止将上述开关改回 `true`。本次不改写既有数据，不操作硬件；运行命令不变。


XY诊断开关离线验证：以下六模块167项通过，追加高度/姿态/关节限位保护测试后
`test_insertion_movej.py` 27项全部通过，无跳过；未连接机械臂。

```bash
../../scripts/python.sh V4 -m pytest test/test_insertion_movej.py test/test_insertion_teaching.py test/test_insertion_torque_collection.py test/test_insertion_calibration.py test/test_torque_experiment.py test/test_placement_recording.py -q
../../scripts/python.sh V4 -m pytest test/test_insertion_movej.py -q
```


四种下降控制的独立电机对比见 F6竖直下降对比（`docs/vertical_descent_comparison.md`）。

### 采用第2组方案重新采集正常/受阻数据

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition both --trials 10 --check-only
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition both --trials 10 --execute
```

一次装管先确认10次正常，再确认10次实际受阻；每次在220mm调整XY、Enter试插，目标200mm。
受阻时Enter停止，随后Enter确认实际类别，`r+Enter`排除本次，`q+Enter`保持结束。
力矩报警仍只记录，不作为标签或自动停止依据；正常和受阻数据均由现场观察确认。
每次确认后退220mm，全程保持夹持；全部完成后回观察位，由操作者扶稳后Enter张爪。

下降仍记录100Hz请求的六轴电机位置/速度/电流/估算力矩、法兰位姿、反馈时戳及检测特征；
原有全程相机图像、六轴电机及夹爪开度/夹持力/状态记录保持启用。
执行器使用记录循环已检查的新鲜反馈缓存，以50Hz检查响应，避免反复调用阻塞式多帧快照。
`descent_plan.json`保存所选1mm目标索引和名义时间；`responses.json`保存响应时刻、延迟、关节变化及Z下降量。
`metadata.json.movej_control`及`obstruction_protocol.movej_control`保存控制配置，记录版本为9。

采完后仍使用本次会话目录进行离线标定，不改原数据：

```bash
../../scripts/python.sh V4 scripts/calibrate_insertion_obstruction.py /绝对路径/本次采集目录
```

## 夹爪累计偏移与J2斜率测试模式

在独立力矩采集命令中增加`--signal-test-mode record`或`--signal-test-mode stop`启用。
不指定此参数时沿用原采集行为。两通道独立记录，不加权，不增加80ms越界持续条件。

固定检测定义：

- 夹爪：只使用本次实际发令后`descending`阶段数据，每160ms形成不重叠均值；
  首800ms完成初始化。当前块先与此前所有已完成块的运行均值/样本标准差比较，再更新统计。
  标准差下限0.001N。令`d=(当前块均值−此前均值)/max(此前标准差,0.001N)`，
  向下累计分数`C=max(0,C−d−0.5)`，`C>5`首次触发并锁存。
- J2：当前及过去160ms电流求均值，在最近0.8秒平滑值上做时间线性回归；
  正向斜率大于`0.5483048642983211 A/s`首次触发并锁存。
  该门限由20261118主20次记录的峰值间隔选出，是实验门限，尚未经过跨槽位验证。
- 两通道约下降0.96秒后才有完整特征。无静止基线、无正常参考曲线、无高度门控。
  仍记录原2秒基线供分析，但新检测器不使用它；原无接触接近校准和运动保护照常执行。
  仅接收J2/J3/夹爪源时间戳均前进的帧；重复帧不累计，时间倒退报错；
  接收间隔大于160ms会记录`signal_test_gap_reset`并重置计算窗口、重新预热，保留首次触发记录。

先只记录两通道触发、观察完整变化（接触时仍需人工Enter及时停止）：

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 \
  --torque-condition both --trials 10 --signal-test-mode record --execute
```

测试任一通道触发停车，并报告触发来源：

```bash
../../scripts/python.sh V4 scripts/insertion_teaching.py F6 \
  --torque-condition both --trials 10 --signal-test-mode stop --execute
```

将`--execute`换成`--check-only`可无设备检查；`both`可换成`normal`或`blocked`单独采一类。
`stop`模式在夹爪累计分数大于5或J2斜率大于0.5483048642983211 A/s时，
任一条件满足即调用现有停止线程、关节保持流程，
保存原因为`signal_test_detected`，随后由操作者确认实物类别再退220mm继续。
终端会报告“夹爪反馈累计向下偏移”“J2电流上升斜率”，同一采样时刻两者触发则同时报告。
`metadata.json`的`signal_test_stop_sources`、`signal_test_detection.json`的`stop_sources`
以及停止请求/保持完成事件的`signal_test_sources`保存来源（`gripper`/`j2`）。
`record`模式仍只记录、不自动停车。Enter/q停止、无Z进展、反馈时效、姿态及关节限位保护继续有效。
没有触发不表示实际无受阻；请按实物状态及时停止。

输出独立保存在`experiments/insertion_signal_test/both/时间戳/`，不混入原力矩采集目录。
`session.json`的`collection_mode=insertion_signal_test`，逐次保存：

- `samples.csv`：原始反馈和`signal_test_*`列，包括均值、斜率、累计偏移、归一化分数、
  就绪状态、当前越界和首次触发锁存。累计块结果在下个块完成前保持上一值，不代表每帧重新累计。
- `events.jsonl`：`signal_test_j2_first_alert`、`signal_test_gripper_first_alert`分别记录首次触发时间和高度。
- `signal_test_detection.json`：固定算法参数与出处、两个通道首次触发、可用样本数、缺口重置数、
  结束原因及下降是否完整。`score`分别为`C/5`和`max(0,斜率)/0.5483048642983211`，不是概率。
- `metadata.json` / `labels.json`：仍需人工确认类别。测试停车导致的正常片段可作为误报样本保存计数，
  但标记`completed_descent=false`且`physical_success=null`，不声称完成正常插入。
  没有确认保持成功时禁止自动退让/继续。

SDK夹爪反馈有负值，向下偏移只描述反馈数值变化，不代表真实轴向接触力。

本次接入验证（2026-11-20，无硬件操作）：

```bash
../../scripts/python.sh V4 -m pytest \
  test/test_insertion_signal_test.py test/test_j2_trend_replay.py \
  test/test_cumulative_obstruction_replay.py test/test_insertion_torque_collection.py \
  test/test_torque_experiment.py test/test_insertion_teaching.py test/test_insertion_calibration.py -q
```

结果158 passed，无跳过。使用上方`stop --check-only`命令检查通过，不连接设备。
历史30次记录经在线接入层重放，其逐帧斜率、累计分数和首次触发与直接因果核心计算完全一致；
原文件SHA256复核未变。结果在
`output/insertion_torque_analysis/signal_test_integration_20261120_161557_895479/verification.json`。
这不代表已经完成新槽位或实机停车性能验证。

任一通道停车规则更新验证（2026-11-20）：

```bash
../../scripts/python.sh V4 -m pytest test/test_insertion_signal_test.py test/test_insertion_torque_collection.py test/test_torque_experiment.py -q
```

结果63 passed，无跳过。覆盖J2单独触发、夹爪单独触发、同帧双触发来源记录、
后续触发不覆盖首次来源、只记录模式及停止保持集成。上方`stop --check-only`检查通过；未操作实机。
