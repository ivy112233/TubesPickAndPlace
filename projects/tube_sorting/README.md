# Piper V4 试管抓放

## 选择抓放方法

[操作指南](START_HERE.md) 汇总了启动命令、运行条件和 PPO 权重更新步骤。以下命令从 `projects/tube_sorting/` 运行。

| 方法 | 默认入口 | 主要代码 |
| --- | --- | --- |
| 视觉伺服 | `./scripts/run_visual_servo.sh` | [visual_servo/](visual_servo/README.md) · 双观察位、LK 或 TAPIR 跟踪、PD 对准 |
| Grid02 直指版 PPO | `./scripts/run_ppo.sh` | [ppo/](ppo/README.md) · 策略推理、视觉精调和单管抓放 |

两个入口默认都不连接设备。Grid02 因缺少 A 臂参考，目前仅可做模型自检。下文的双观察位、扫码、连续纠偏和 Episode 属于视觉伺服流程。

[common/](common/README.md) 提供两套方法共用的硬件、标定、视觉、运动学和工位参数。Python 按实际目录导入 `tube_sorting.common` 和 `tube_sorting.visual_servo`。仓库共享的 `.venv` 和跨项目基础库 `projects/common/` 仍由启动脚本加载。

## 项目导航

| 任务 | 入口 |
| --- | --- |
| 理解软件流程 | [模块与数据流](docs/workflow_overview.md) · [两观察位抓放流程](docs/observation2_cycle.md) |
| 标定与示教 | [手眼标定](docs/handeye_calibration.md) · [抓取与放置对准示教](docs/grasp_teaching.md) · [插入示教](docs/insertion_teaching.md) |
| 新基座单管测试 | [中央 ID 4 独立抓取（伺服 Z 250 mm）](docs/central_grasp.md) |
| 抓取与运行记录 | [独立抓取](docs/grasp_only.md) · [GUI 运行记录](docs/gui_episodes.md) |
| 查阅早期设计 | [设计方案](docs/history/plan.md) · [实施记录](docs/history/implementation_status.md) |

运行配置放在 `config/`，操作脚本放在 `scripts/`，视觉伺服离线测试和回放样本放在 `test/`，PPO 测试在 `ppo/test_*.py`。
标定、示教和几何数据放在 `data/`，各次运行和实验的输出放在 `output/`。`results/slot_approach/` 中的链接供历史记录使用。
操作文档放在 `docs/`，早期方案与阶段记录放在 `docs/history/`，本地竞赛申报材料放在 `docs/challenge_race/`。

### 中央单码观察投影

指定 `--center-marker-roi` 后，全局观察默认执行中央码初定位和试管架视觉精定位。程序用单码建立双盒空间模型，再在原图中匹配红色管口圆环和外露的白色分格板交点。先用交错分组的一半特征搜索尺度、迭代位姿，另一半用于复核。复核改善后再用两组有效特征与中央码联合求解。两盒共用一个刚体位姿，分格板和管口分别按各自的高度投影。这里的误差指标来自图像匹配，不代表机械臂实测精度。

在 V4 目录回放保存的全局观察位 3 图像，无需连接设备。换图时同步更换 ROI 和观察目录。

```bash
out="output/runs/central_grasp/replay_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_slot_approach.py --observe-only \
  --replay-observation output/runs/central_grasp/global_20261213_152616/observation \
  --observation-position 3 --center-marker-roi 280 180 120 120 \
  --check-occupancy --output "$out"
```

查看 `run_report.json` 中的 `refinement`。精定位成功时状态为 `refined`，`supported_boxes` 标出有分布式特征支撑的盒子，`validation` 记录留出点的误差。若特征不足、中央码重投影误差超限或复核未改善，观察流程会提示 `marker_only` 和原因，此时投影和占用仅供检查。单码本身的识别或 PnP 失败仍会终止运行。

| 输出 | 内容 |
|---|---|
| `rack_pose_marker.json` 和 `projection_marker/` | 精定位前的单码位姿及双层投影 |
| `rack_pose.json` 和 `projection/` | 本次实际采用的位姿及双层投影 |
| `occupancy_overlay.png` | 添加 `--check-occupancy` 时，基于最终管口投影的两盒占用 |

新布局使用两盒之间的 ArUco ID 4，白底边长 30 mm，黑框边长 22.5 mm，两侧距分格板各 17.5 mm。架体系 X 沿 A 至 K 行，Y 由盒 1 指向盒 2。码面及管口为 Z=0 mm，分格板面为 Z=−15 mm。槽位 XY 沿用原实测表。[中央码架体几何](data/geometry/central_aruco/rack_geometry_m.json)

将机械臂手动示教到新观察位并停稳后，以下命令只读保存当前关节和法兰反馈。每次示教使用新文件名。

```bash
../../scripts/python.sh V4 scripts/test_grasp_observation.py --save-observation \
  --observation-pose data/central_marker_observation_01.json
```

照片中的左侧旧码与中央码均为 ID 4，可留在原处。用该观察位的腕部原图确定包住中央黑框的矩形，排除左右旧码。以下命令中的 `X Y W H` 应替换为矩形左上角和宽高，单位为腕部原图像素。在项目目录执行，实机会移动到指定的示教位，采图后保持。

```bash
../../scripts/python.sh V4 scripts/run_slot_approach.py --execute --observe-only \
  --observation-pose data/central_marker_observation_01.json --center-marker-roi X Y W H
```

结果目录的 `projection/boxes_slot_top_z-15mm_overlay.png` 是分格板中心投影，`projection/boxes_tube_top_z0mm_overlay.png` 是对应管口中心投影，每张图各含两盒共 200 个点。如果需要重选区域，可以用同一帧复算，将 `--execute --observation-pose ...` 换成 `--replay-observation <本次运行目录>/observation`。未选用中央码模式的旧流程仍读取各自的原几何。

## 扫码姿态J6范围检查（2026-10-26）

扫码正向约+2.9rad附近已出现重复驱动故障/失能，原 `[-3,3] rad` 扫转范围尚未通过实机验证。
新增独立工具，默认仅回读J6控制器限位并记录约20Hz驱动状态，不使能、不复位、不发送运动或夹爪命令：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/diagnostics/check_scan_j6_range.py
```

明确指定 `--execute`、局部检查窗口、边界余量和负载说明后，才允许操作员每步输入 `MOVE` 旋转。
工具要求已处于扫码起始姿态，不自动接近边界或回零，也不自动改扫码配置。
额外检查的操作见 [J6范围检查操作指南](docs/scan_j6_range_inspection.md)；
不要用重复触发故障的方式寻找极限。18:41运行中正向到达约+2.724rad，
负向目标-3rad时在约-2.9194rad（-167.27°）停滞后J6故障/失能；未确定具体保护原因。
现将范围收窄到 `[-2.7,2.7] rad`（约±154.7°），负向内退约0.2194rad，正向也略收窄。
这是缩小后的运行窗口，不代表新姿态下整段路线已通过实机验证。

## 放置前扫码入库（2026-10-26）

完整GUI流程新增：抓取抬升 → 持管回观察位1 → 到扫码关节位 → 仅J6连续扫转，
等待扫码枪输出编号并按Enter → 数据库提交成功 → 持管回观察位1 → 原盒2放置及按压/复核。
扫码期间始终保持夹持。GUI增加编号显示和“扫码入库记录”，编号与源槽、目标槽、时间、实际反馈、运行证据关联保存；前导零保留。
当前扫码位使用2026-10-26 18:44:15只读CAN回读关节角：
`[-0.951204442,1.199809141,-0.338105183,-0.658617447,-0.885702236,0.100007366] rad`。
反馈、采样来源和前一个扫码位保存在 [扫码位记录](data/scan_poses/scan_pose_20261026_184415.json)，
实际动作读取 `config/observation2_cycle.yaml.barcode_scan.joint_rad`。
原第一行关节角仅留作配置参考，旧 `data/scanning_pose.json` 不用于当前扫码动作。
此次只读保存未移动机械臂；新姿态下的往返扫转区间未验证。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
# 先用模拟流程检查扫码枪和GUI输入；不连接CAN或相机。
./scripts/run_visual_servo.sh
# 完成现场运动路径检查后，使用实机后端；点击“开始抓放”才运动。
./scripts/run_visual_servo.sh --physical
```

窗口保持前台，输入法切到英文。选槽并开始后，等到“等待扫码 + Enter”再扫描；
无需点击输入框，窗口内焦点在任意控件均可接收。模拟流程也等待真实编号，可用键盘输入测试编号后按Enter。
成功显示“编号 … 已入库，继续放置”；空编号不能放行。
仅扫码阶段接收输入，Enter不会启动抓放；请用鼠标点击开始。
超时、磁盘写入失败、反馈异常或停止均结束本次流程并保持，不进入放置，不自动松爪或重试。
已入库后放置中断的记录保留为需人工核对，不能把“入库”当成试管已物理放置成功。

扫码位、独立30%移动/30%旋转速度、J6绝对范围 `[-2.7,2.7] rad`、
90秒等待预算位于 `config/observation2_cycle.yaml.barcode_scan`。
扫码速度不随GUI运输速度调整。当前为连续模式，不再每0.1rad停一次；
先到正向端点，再执行“负端→正端”两次往返，端点保留到位检查，扫码成功立即请求当前关节保持并等待停稳。
未读到编号则在两次往返完成或90秒超时时失败，保持夹持、不放置。
当前范围跨度约309.4°；往返两次不等于同方向旋转两圈，也不保证360°覆盖。
连续扫转的源反馈和实际覆盖跨度写入 `barcode_scan/rotation_feedback.jsonl`、`rotation_summary.json`。
`step_rad: 0.1` 仅用于显式选择 `motion_mode: step` 的旧模式。
超时从扫码位验证通过后开始。限位、到位及现有硬件反馈看门狗继续有效；本次仅做离线验证，Piper X/v189/can0新扫码路线仍需现场检查。

正式编号库：`data/gui/physical_barcodes.sqlite3`；模拟编号库：`data/gui/simulation_barcodes.sqlite3`。
当前为测试模式：`barcode_scan.reject_duplicate_barcodes: false`，同一试管编号允许在不同运行中重复扫码。
每次运行保留独立入库/放置记录，更新状态只影响对应attempt，旧记录不覆盖。
原数据库中的历史条目自动复制到支持重复编号的新记录表，原表保留；不需要清空数据库。
以后需要恢复编号唯一性检查时，将该项改为 `true`。同一次运行仍只接受一条完整扫码，防止重复提交。
每次运行的 `attempts/attempt_.../barcode_scan/` 保存 `scan_plan.json`、`barcode.json`，失败时保存 `scan_failure.json`；
Episode总报告也关联编号。GUI“扫码入库记录”查看最近200条，双击打开该次运行证据。
关闭时先点击停止，等任务结束及设备关闭，再关闭窗口。

放置数据记录已默认开启：每个attempt下的 `placement_recording/preparation` 与 `insertion`
分别保存空爪放置对准和实际持管放置；六轴电流/估算力矩、实际关节角、指令终点误差及阶段下降量目标50Hz记录，
腕部原图按现有相机流保存无损PNG，保留来源时间戳和原始失败信息。数据默认未标注，不以命令完成判物理成功。
字段、对齐方法与“统计特征基线→小型因果TCN→视觉融合纠偏”的训练建议见 [放置训练数据说明](docs/placement_training.md)。
本次仅离线验证；未连接CAN/相机、未运行新运动路线或训练模型。
最新离线全量验证：1364项通过，无跳过，3条既有Torch/ONNX警告。
模拟端到端记录样例位于 `output/tests/placement_recording_demo/20261026_161318_869875/`，
明确标记为simulation与synthetic，不可当作实机训练样本。

启用扫码的完整流程必须通过上述GUI提供输入接收器；旧命令行 `--full-cycle` 没有接收器，会在连接硬件前明确拒绝。
`--align-only`、仅接近、抓取示教等原独立操作不增加扫码。
若确需原无扫码完整流程，应使用独立配置显式设置 `barcode_scan.enabled: false`。

离线验证：`env -u PYTHONPATH ../../scripts/python.sh V4 -m pytest test -q --tb=short`
全量1310项通过、无跳过（3条既有Torch/ONNX警告）；随后补充失焦半条编号保护，
`test/test_barcode_scan.py` 31项通过。覆盖扫码后才允许放置、超时/取消/反馈/磁盘失败、
重复编号、前导零、跨阶段及跨试管输入、Tk控件按键优先级和模拟入库完整流程。
验证对象为模拟接口，未连接Piper X/v189/can0或相机，未验证物理路线与扫码枪实测效果。

## 短曝光跟踪段采集实验

新增独立命令行入口，先静态预览，再通过ArUco定位及投影初始化，沿预检路径接近，到粗位置保持并结束。
采集入口不运行TAPIR或视觉回退；仅连续保存观察位2投影初始化至粗位置的原图，不保存到观察位2之前的连续图像。
支持曝光范围/回读验证、跟踪段完整记录及离线LK回放，不执行XY伺服、夹爪收窄或下降抓取。
采集只需 `--exposure 100 --slot G3`；省略槽号只做静态预览。
新数据自动保存到 `output/tests/exposure_capture/exposure_100/<时间戳>_G3/`。
三档曝光各两次的可复制命令与停止顺序见 [短曝光实验指南](docs/exposure_capture.md)。

## 终端日志

2026-10-26修复：抓取识别失败的ROI/帧号等信息可能含NumPy整数，Episode历史写入前统一转换为JSON原生类型，
避免 `Object of type int64 is not JSON serializable`。其他历史记录异常独立存入总报告的 `gui_error`，
保留工作流原始 `error`、`failure`、阶段和动作标记，不再以保存异常替换原始识别失败。
本次用12:25的D5失败帧离线复现并验证保存修复，相关测试45项通过；未改变视觉阈值或执行实机动作。

扫码数据库同样使用统一JSON转换，支持放置按压记录内的 `RobotSnapshot` 与NumPy数据。
若动作完成后的入库结果更新仍出错，总报告保留动作标记，并在 `error` 和GUI日志显示具体原因；
此时不要仅为清除失败状态而重复抓放，应先核对本次记录和实物。

运行日志统一使用 Python `logging`，默认显示 DEBUG 及以上全部等级，无需额外安装依赖。
DEBUG 为蓝色（TCP误差、图像误差、伺服响应、跟踪及运行参数），INFO 为绿色，ERROR 为红色。
INFO 使用 Python 标准级别名称，日志格式为：

```text
2026-10-23 14:30:00 | observation2_cycle.py [130] | INFO | Phase 2: 前往放置粗位置
```

完整循环的阶段编号固定为：0 加载预热TAPIR（仅选用TAPIR时）、1 更新占用、2 前往放置粗位置、3 进行放置伺服、
4 保存伺服结果、5 前往抓取观察位、6 跟踪目标试管、7 进行抓取伺服、8 下降抓取、
9 前往放置、10 进行按压、11 执行成功更新库存。
仅对准模式、禁用按压、从观察位2开始等情况只显示实际执行的阶段；编号不重新排列。
失败、取消或资源清理失败时不输出 Phase 11。

终端显示 ANSI 颜色；GUI 日志窗口用文字标签显示同样的等级颜色（DEBUG蓝、INFO绿、ERROR红），
多行异常堆栈也显示为红色。一键复制及本次运行的 `console.log` 保留纯文本，不包含色码。
命令行的 JSON 结果摘要及离线诊断数据输出保留原有接口。
后续模块通过 `terminal_logging.get_logger(__name__)` 获取 logger，使用
`logger.debug(...)`、`logger.info(...)`、`logger.error(...)`，异常堆栈使用 `logger.exception(...)`。

GUI颜色与日志验证（在V4目录执行，不连接硬件）：

```bash
env -u PYTHONPATH ../../scripts/python.sh V4 -m pytest \
  test/test_terminal_logging.py test/test_cycle_gui.py \
  test/test_cycle_episode_state.py test/test_gui_tapir_preload.py \
  test/test_observation_refresh.py -q
```

2026-10-23：54项通过，0跳过；验证真实Tk文字标签颜色、错误堆栈颜色、日志复制与纯文本保存。

## 当前运动与默认速度（2026-10-24）

GUI及配置的MoveL默认速度为10%，抓取和放置XY伺服默认各20%。
MoveL一栏同时控制抓取下降/抬升、放置下降/抬升及闭爪按压/退出。
重启GUI后，旧版本速度偏好中的MoveL/两个伺服速度采用这次新默认值；槽号、库存和运输速度继续恢复。
之后手动选择并开始任务的速度仍会保存，在后续启动时恢复。
跟踪高位、末段接近、重建回退和恢复前进统一使用20% MoveJ，独立读取
`config/grasp_only.yaml` 的 `grasp.high_speed_percent`、`grasp.approach_speed_percent` 和
`tracking_jaw_switch.return_speed_percent`。GUI“观察 / 运输 %”一栏不再覆盖这些跟踪速度；
观察位、放置接近与运输仍使用各自原有速度设置。重启GUI后生效。
此前末段快速接近的原因及此次20%调整见 [跟踪接近速度分析](docs/tracking_approach_speed_20261023.md)。

抓取下降、夹取后上升50mm、放置插入、松爪后抬升及闭爪按压/退出
均使用**单次竖直MoveL，默认10%**；
带管从观察位1直接MoveJ到目标槽上方、法兰Z=250mm，再MoveL下降放置，已取消观察位1原地先降到250mm。
最开始空夹爪准备盒2放置位时，从观察位1直接MoveJ到法兰Z=193mm粗位置，已取消该阶段的250mm过渡点；随后视觉伺服并记录放置位。
其余运动使用 **EAIK＋MoveJ**，保存的观察位关节角直接MoveJ。除新增扫码J6小步扫转外，每个阶段只发送终点，不插入分段点。
抓放下降目标固定roll=π、pitch=0，保留yaw；运行方式与说明见 [运动方式说明](docs/eaik_xy_servo.md)。

放置伺服的二维误差验收为 `sqrt(du²+dv²)≤1.0 px`。接近目标时最大XY步长为1mm。
首次达标后保持静止，连续采集3帧新图，每帧误差均达标且三帧中心最大两两距离≤1px，才报告对准；
保存放置位前重新核对这3帧，确认期间不发送运动命令。参数位于 `config/slot_approach.yaml` 的 `servo`。

## 两观察位抓取与共用示教（2026-10-21）

抓取中心检测现统一为 `inner_rim_edge_v1`：提取原候选边缘，在内暗外亮的内圈上拟合
椭圆，按整圈边缘支持筛选；用于TAPIR失效重建、粗位置交接、每步XY测量和抓取示教。
不自动退回外圈，也不把跟踪预测当成实测中心。预览中青色椭圆标注 `INNER RIM`。
管口测量/XY伺服已取消250ms结果年龄看门狗；逐步使用停稳后采集的新图，
保留单次取帧10秒及伺服总超时、时间戳/帧号推进和实测中心身份检查。
上一中心仅用于搜索ROI，取消其2秒、3mm、0.005rad先验门槛。
TAPIR接近阶段的跟踪失效保护及硬件反馈、限位、路径、步长和行程检查保留。
在线每轮廓41个候选；诊断默认801个仅用于离线比较。
旧抓取示教会在启动时从哈希校验过的、已确认物理对准的原图，用同一在线方法重测参考像素，
保存在本次运行的 `settings.grasp_reference.reference_remeasurement`，不覆盖原校准文件。
当前F4参考由 `(339.7633,343.1942)` 重测为约 `(339.9670,343.2018)`。
原图无法通过新检测时会在启动前报错，此时再用 `--mode grasp` 重新示教。

接近时使用真实TAPIR；失效时保持并返回最后稳定帧的实际关节姿态，在新图中以该帧可见内点为先验拟合管口并重建TAPIR；193mm粗位置取得首个合格管口椭圆中心后，停止TAPIR，后续每帧重新RANSAC拟合口沿中心做XY伺服，不再要求跟踪有效点数。当前抓取姿态为竖直 `[π,0,-π/2]`；30/13mm两阶段对准及原PD限制保留。

两次对准顺序：先保持30mm开度，完成误差≤3px的连续两帧确认；第一阶段不通过就不收爪。
随后视觉线程确认暂停，收至13mm并验证开度、等待停稳，再恢复检测并采新图完成第二次≤3px对准。
收爪过程不运行管口检测，也不沿用收爪前的测量作为第二次对准结果。
完整模式只有两阶段均通过后才允许下降；`--align-only`仍在第二次对准后保持结束。

抓取中心复用放置中心，当前 `(340,334)`；保存抓取专用视差后自动使用示教的管口中心参考。没有抓取示教时报告临时参考状态，不能据此认定物理夹持轴已准确对准。统一示教入口增加 `--mode grasp|placement`，默认placement保持原动作，共用GUI/步长控件：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
# 先做抓取专用示教：有管槽，竖直193mm、13mm开度，手动XY对准后保存
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/calibration/teach_placement_parallax.py K10 --mode grasp --step-mm 0.5
# 示教后从观察位2运行至视觉对准，不抓取/放置
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_observation2_cycle.py K10 --execute --from-observation-2 --align-only --speed-percent 20
```

以上命令会实际移动机械臂。示教中D/A=±X，W/S=±Y，步长0.1～5mm可调整，空格停稳冻结，点击管口中心附近并确认后Enter保存，Q退出保持；固定Z/RPY和开度。抓取数据独立存 `data/calibration/image_servo/grasp_parallax/`，放置原数据不覆盖；首次实际保存后才生成抓取latest。详见 [示教代码和数据目录](docs/grasp_teaching.md) 与 [两观察位流程](docs/observation2_cycle.md)。

## 独立抓取观察位1测试（2026-10-20）

新增 `scripts/test_grasp_observation.py <盒1槽号> --execute`：到新增抓取观察位1 → 仅左ID4四点PnP → 保存管顶基座坐标 → 默认10%速度到粗接近位 → 用实际反馈姿态投影并标记管顶后保持。`--speed-percent 20` 可统一调整观察位MoveJ及粗接近MoveL速度（整数1～100）。原全局观察位 `survey_seed` 保留。已只读保存当前观察位至 `data/grasp_observation_1.json`；结果统一位于 `output/tests/grasp_observation_1/`。本次53项专项测试通过，已保存历史图像离线回放；新实机采图被 `realsense-viewer` 占用阻止，未发送运动命令。命令、坐标约定、证据与限制见 [独立测试说明](docs/grasp_observation_test.md)。

## 抓取仅替换跟踪（2026-10-20）

`run_grasp.py` 当前保留 **V4观察位 → 双码占用/左码PnP粗定位 → 原高低位接近 → 原口沿中心检测和PD视觉伺服 → 原下降闭爪抬升**，只将跟踪替换为V1.6架体＋LK光流实现。跟踪读取V4已有的双码管顶投影作为初始架体网格，不调用V1.6观察检测、观察位、四角插值、高位复核或雅可比伺服。所有V4放置入口、检测、伺服及配置保持不变。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
# V4观察/粗定位＋V1.6跟踪＋V4两阶段PD对准，不抓取
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_grasp.py H5 --execute --align-only
# 相同前序流程，对准后执行V4原下降/抓取/抬升
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_grasp.py H5 --execute
```

以上命令会移动Piper X/v189。槽号替换为盒1实际有管位置；先核对can0、相机序列号、工作区域和急停，退出并释放设备后再运行其他控制程序。观察位仍读取 `run_profile.yaml.survey_seed`（开度0mm），粗XY仍来自左码PnP，初始跟踪网格来自ID4＋ID3管顶投影；粗低位仍为法兰195mm、高位225mm。像素目标 `[339,336]`、30/13mm两阶段、3/3px容差、PD方向/增益及16mm下降/7mm闭爪/30mm抬升均保留。接近速度默认5%，原 `--speed-percent` 覆盖行为不变。

跟踪专用配置为 `config/grasp_tracking_v16.yaml`，只含V1.6跟踪参数和跟踪期间的局部管口融合参数，没有观察位、粗定位、机械臂或伺服参数。`config/grasp_only.yaml` 仍控制V4抓取。`--settings`恢复原用法，`--v16-config`已撤除；此前整段V1.6抓取迁移不再接入默认入口。光流跟踪失效时停止并保持，不触发TAPIR专用切档/AMS回退；PnP和粗规划完成后先张开30mm并验证，再采新图初始化跟踪；接近途中保持30mm，粗位置继续核对开度。跟踪始终只是V4伺服检测的ROI先验，伺服仍只接受原检测器的新鲜实测中心。

`--tracking-only`使用同一V1.6跟踪，按 `--final-gripper-width-mm` 设置最终开度后保持结束；`--observe-only`、`--project-only`及离线图像/观察回放仍为V4原行为。原Tk预览、停止/清理和新输出目录方式保留；运行结果写入 `output/runs/grasp_only/`，`run_report.json.tracking_backend`明确标为 `v1_6_optical_flow`。详情见 [grasp_only.md](docs/grasp_only.md)。本次只做离线/模拟检查，未操作相机/CAN或机械臂。

验证：完整离线套件 **894 passed、3条既有ONNX/Torch警告、无跳过**。65个原配置/观察/标定/硬件/伺服文件哈希及8个关键函数/类校验一致；测试覆盖同一V4观察/粗规划路径、跟踪交接、原PD伺服与失败保持。保存的V4原图仅用于静态及已知小位移重放，不能代替真实接近过程验证。未操作相机/CAN/机械臂。日志 `/tmp/v4_tracking_only_correction_full_20261020.txt`。

## 独立视差示教新流程（2026-10-19）

`teach_placement_parallax.py <空槽>` 现为：观察位双码/占用检查 → 开15mm等人工放置，在终端Enter → 闭7mm → 粗接近法兰Z=0.210m → D/A、W/S固定Z/RPY调整XY → O开30mm并锁定XY → Z竖直降至视觉伺服高度0.193m并自动冻结静止图 → 点击下边界中点、勾选确认，在窗口Enter保存。参数独立保存在 `config/placement_teaching.yaml.manual_assembly`；下降速度3%，保留IK、范围、反馈、静止和取消检查。记录区分210mm对准姿态与193mm/30mm点选条件；沿用原中心开度时显式标记未验证，不改写原中心文件。操作及命令见 [标定说明](scripts/calibration/README.md)。本次专项58项、全量456项通过，覆盖初始Enter装配、阶段先后约束、开爪/下降失败、点选前禁止保存、最终条件及中心开度迁移记录；已用当前12mm中心文件做离线启动预检。未操作硬件。下方旧示教的12mm/193mm直接XY及空格点选说明为历史。

## 粗接近到位检查等待静止窗口（2026-10-19）

`SlotApproachDevices.verify_arrival()` 已复用伺服的 `acquire_settled_pair()`：在 `servo.capture_timeout_s` 限定时间内（当前10秒，无servo配置时默认10秒）滚动等待约0.8秒的静止图像/反馈窗口，丢弃仍在运动的旧窗口；通过后再按原门限核对物理TCP XY、法兰Z、RPY及夹爪开度。静止门限保持位置变化≤0.5mm、姿态变化≤0.005rad、任一关节变化≤0.002rad，反馈新鲜度、时间配对及故障/取消检查保留。持续运动至超时、陈旧反馈、取消或静止后的到位误差不合格均停止，不进入后续检测/伺服。

专项90项通过，新增验证覆盖先运动后停稳成功、持续运动超时、陈旧反馈、等待中取消及虽静止但位置不符。未连接或移动机械臂；运行命令不变。

## 伺服后回观察位：竖直抬升后MoveJ（2026-10-19）

对准并保存193mm处原始反馈后，先保持当前XY/RPY，以30%速度执行一次MoveL竖直抬到法兰Z=0.250m；确认抬升位姿及开度后，调用 `devices.arm.move_joint(config["survey_seed"]["joint_rad"], 30)` 直接回保存观察位，底层为 `PiperHardware.move_to_joint_target()` → SDK `robot.move_j()`。第二段不经过低位横移/旋转及再次竖直抬升的笛卡尔分段规划。验证：专项62项、全量433项通过；历史H2实际姿态到0.250m的115个连续IK采样点通过，观察位关节目标在限位内。验证对象为Piper X/v189、can0配置，仅离线/模拟接口，未连接或移动硬件。到位同时核对观察位XYZ/RPY、六关节角、开度及反馈新鲜度，随后才开15mm等待Enter。抬升失败不发送MoveJ，MoveJ或到位检查失败不开15mm，沿用主流程保持/清理。

`return_to_observation_plan.json` 当前格式为 `kind=lift_then_joint_observation_return`，`steps` 按顺序记录 `move_l` 抬升段和 `move_j` 观察位关节目标。该回程使用 `transit_flange_z_m: 0.25`；Enter后闭7mm并返回保存XY/RPY及Z=0.200m的既有流程保持。未操作硬件。

## ArUco图像边距（2026-10-18）

共享ArUco检测参数 `minDistanceToBorder` 从OpenCV默认3改为 **1 px**，保留亚像素角点细化、双码完整性和1px重投影检查。对本次 `20261018_222640_076958_box2_H2_execute` 保存的失败原图离线复测，ID4/ID3共8角点均通过，逐码RMS为0.573/0.488px，总RMS为0.532px。运行命令不变，重新启动脚本使用新参数；未操作硬件，未修改历史运行证据。

## 对准姿态保存与人工装配流程（2026-10-18 当前行为）

主入口 `scripts/run_slot_approach.py <槽号>` 已连接：观察位双码占用识别 → 左ID4槽位粗坐标计算与接近 → 按目标行/列选择下边界和左右侧线方法 → 停稳采图的PD视觉伺服。第1列左侧/第10列右侧用端点拟合，其余侧线用竖向梯度；K行下边界用多列竖线终点拟合，其余行用横向梯度。两种检测均求左右交点的校正平面中点，再映回原图。

**当前完整顺序：视觉对准 → 保存名义法兰Z=0.193m处的实际XYZ/RPY与六关节角 → 保持XY/RPY以MoveL抬到0.25m，再MoveJ直接回观察位 → 夹爪张开15mm → 等待人工装配并按Enter → 闭合到7mm并验证 → 移动到保存的X/Y和RPY、法兰Z=0.200m → 到位验证后保持并结束。** 已取消到0.185m的下降步骤；到200mm后不再发送后续运动，也不自动释放或回零。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py H2
```

上述命令会实际运动，替换 `H2` 可选择盒2当前空槽。默认实时窗口提示等待装配时，点击该窗口并按Enter继续；提前按键无效。`servo.live_preview: false` 时改在交互终端按Enter，重定向输入/EOF不会自动确认。等待期间持续检查反馈、观察位及15mm开度；窗口Q/Esc/关闭或终端Ctrl+C停止并执行原保持/清理流程。总预算 `run_timeout_s: 600` 包含人工等待。

每次运行目录为 `output/runs/slot_approach/<时间>_box2_<槽号>_execute/`：

- `aligned_pose.json` 保留0.193m对准阶段的实际法兰XYZ/RPY、六关节rad/deg（joint1～joint6顺序）、物理TCP XYZ、开度、反馈时间戳、槽号和最终对准证据。保存失败不离开对准位；返回0.200m后不覆盖该文件。关闭 `placement_demo.enabled` 仍保存对准位。
- `placement_demo.json` 记录回观察位、开15mm、等待Enter、闭7mm、返回保存XY/RPY及200mm高度各阶段，`return_target_flange_pose_m_rad` 是200mm返回目标，`final_flange_pose_m_rad` 是最终实测位姿，`descent_executed: false`。回观察位的MoveL＋MoveJ步骤保存在 `return_to_observation_plan.json`，Enter后的返回路径保存在 `return_to_alignment_plan.json`。
- `run_report.json.aligned_pose` 引用保存姿态文件及SHA256；`servo/servo_report.json` 和逐轮图像保留视觉证据。

返回高度配置为 `placement_demo.return_flange_z_m: 0.200`；保存原始对准反馈仍用 `target_flange_z_m: 0.193`。193/200mm都是基座系法兰高度，SDK TCP偏移为零。返回200mm时保持保存的XY/RPY，关节验收使用该高度下连续规划的IK关节角；193mm处保存的关节角只用于原始记录，不能当成200mm的关节目标。

当前速度保持观察30%、粗接近/返回200mm目标40%、伺服30%。Kp=0.00012 m/px，最大单步5mm；最新H2参考为夹爪中心(340,334)加偏移(-3,-19)，期望点(337,315)，下边界搜索 `row_offset=0.482`。独立人工示教配置不改。下方关于闭爪后下降185mm、旧速度及旧参考的更新属于历史，以本节和当前配置为准。

历史210mm版本验证：全量427项通过，流程/伺服/预览专项56项通过；历史H2姿态回观察位203个采样点、返回保存XY/RPY及210mm高度195个采样点的连续IK预检通过。测试明确禁止到达210mm目标后的额外运动，并检查原193mm保存记录不被覆盖。

本次仅做离线测试和历史姿态运动学预检；对象为Piper X/v189、配置接口can0，未连接CAN/相机或发送实机命令。软件完成不代表真实装配结果已实机验收。

## 边缘列混合侧线检测（2026-10-18）

主程序的粗位置检测及伺服每步检测现在按目标列选择侧线方法：第1列（A1～K1，无I行）左侧用方法2、右侧用方法1；第10列左侧用方法1、右侧用方法2；第2～9列双侧仍用方法1。
方法1直接拟合竖向梯度证据，方法2逐行检测横向下边界、提取外侧终点，再鲁棒拟合侧线。
下边界方案1为原横向梯度检测；下边界方案2为多列内部竖线连续跟踪、终点衰减检测与多列一致拟合。主程序已对K1～K10（第10行）启用方案2，其他行仍用方案1；每次粗位置检测和伺服测量共用该入口。
执行顺序为目标下边界 → 最终左右侧线 → 求交截断 → 校正平面中点 → 映回原图。方案2提取下边界所需的是内部竖线证据，不依赖最终左右侧线。K1左侧用侧线方法2、K10右侧用侧线方法2时，使用其他行的横向终点并排除K行，避免依赖不可靠的最后一行横向梯度；两种方案不存在循环依赖。
保留宽度、位置及拟合检查；选定方案证据不足时拒绝，不自动切换方案兜底。
输出 `boundary.json` 记录 `lower_method`、`lower_detection`、`side_methods` 和逐行/逐列证据。结果图：左线青色、右线紫色、下边界蓝色、截断段黄色、中心绿色十字、目标槽中心投影黄色X。

离线回放 Group1/2，并测试 Group3 多列竖向分割线下端点拟合下边界：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/edge_endpoint_test/run_hybrid.py --group 1 2 3 --production
```

结果在 `test/hybrid_boundary_results/<时间戳>/`，包含 `index.html`、`summary.json`、总览图及每个样本的结果图和九宫格 `steps.jpg`。
`--production` 对三组数据全部运行主程序检测入口，包含侧线截断和中心点计算；省略该参数时，Group3仍保留独立下边界实验图。跟踪与一致拟合代码已共用，内部竖线为1|2至9|10，每列最多贡献一个点，至少三列的一致终点才能拟合下边界。独立实验另存每列 `divider_XX_tracking.png`；主程序完整逐列证据保存在 `lower_detection`。

## 当前默认：双码用于占用，左码用于槽位投影（2026-10-17）

当前速度与PD：观察位移动30%，粗定位全部接近段40%（`coarse_speed_percent`），伺服30%、Kp=0.00012；最终实际下降20%。独立人工示教配置保留原值。

槽宽检查上限已改为**90个校正像素（含90）**，原有下限保持不变。JSON中记录为 `global_options.maximum_pair_width_px: 90.0`，不再由原槽宽偏差门限限制上限。

下边界搜索已改为向下：`boundary.lower_anchor_row_offset: 0.482`，保留上下各0.45槽距的搜索半宽，范围为槽中心下方约0.032～0.932槽距。粗位置首次检测与伺服每步检测共用此配置；不改变检测算法或PD参考点。

`run_slot_approach.py` 在同一张观察位原图上保存两套独立 PnP：

| 用途 | 输入 | 结果文件 |
|---|---|---|
| 两盒试管占用识别，试管口 Z=15mm 采样 | 左ID4 + 右ID3，共8点 | `rack_pose.json` |
| 槽中心 Z=0 投影、槽位基座坐标及粗位置/伺服帧的投影先验 | 仅左ID4，共4点 | `slot_projection_pose.json` |

两套结果共享同一张图、内参和CAD，分别求解，不平均、不加像素补偿。占用识别阈值及偏移不变；目标必须仍由双码占用结果判为空槽。左码结果传入槽位基座坐标、粗接近目标及后续投影，保证粗目标与图像先验使用同一套几何；粗位置与伺服帧仅更新实际法兰反馈的手眼变换，不重新PnP。两套任一求解不通过均停止，不自动换码兜底。默认几何仍为标记Z=−35mm、槽面Z=0。

配置在 `config/slot_approach.yaml` 的 `rack_pose` 和 `slot_projection_pose`。独立人工示教工具保留其自身配置。常规运行命令不变；先查看粗位置投影可运行：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py G5 --coarse-only
```

该命令会实际运动至观察位和粗位置；本次代码验证只使用离线数据，未操作硬件。输出按现有规范保存在 `output/runs/slot_approach/<本次运行>/`，两套姿态和每张投影的码ID/来源均记录在JSON中。下方历史记录若仍描述“所有流程共用双码姿态”，以本节为准。


## 已保存图片的格栅标注 / 三种 PnP 对照（2026-10-17）

新增独立离线工具 `scripts/diagnostics/review_grid_pnp.py H2`，用已保存的观察位与粗位置原图标注隔板顶面的十字中心，对照仅码4、仅码3和双码联合 PnP。它不连接硬件，也不修改生产定位或标定文件。操作、坐标约定、输出和恢复方法见 [离线对照说明](scripts/diagnostics/README.md)。结果位于 `output/tests/grid_pnp_review/`，人工标注也保存在对应测试会话内。


当前已实现模块化软件和离线运行入口，正式设计见 [plan.md](docs/history/plan.md)，研究依据见 [research.md](docs/history/research.md)。实现覆盖模拟抓放、实机适配、空夹爪示教、学习中心接口、TAPIR 连续跟踪、CAD/标记槽位定位、路径准备和失败记录。

**目标槽功能：`run_slot_approach.py` 已自动视觉对准并保存本次槽位的实际关节/法兰/TCP记录，随后执行上节人工装配流程。`teach-slot` 仍是人工调试工具；批量 `register-slots` 和完整自动抓放循环尚未实现。单支源管抓取使用上面的独立 `run_grasp.py`。**

**已经运行完整模拟流程及离线测试，未运行机械臂，也没有得到真实抓放成功率或新模型精度。** 已导入源盒实测几何及 ArUco ID 4，更新观察位，并接入保存图像的 HSV 红色阈值占用检测。两盒共 200 个管口投影点及逐槽占用结果已生成：2026-10-15 复算盒 1 占用 73 槽、盒 2 占用 15 槽，见第 3.1 节；目标槽示教、按压几何和新中心权重仍待补。详细完成状态见 [implementation_status.md](docs/history/implementation_status.md)。

**眼在手上标定及空槽粗定位代码已加入。** 支持静止图像/实际法兰反馈配对、手眼求解、独立验证和盒 2 空槽基座 XYZ 导出；操作流程见 [handeye_calibration.md](docs/handeye_calibration.md)。2026-10-15 已求解用户采集的 20 组圆点板数据，用户明确接受本次精度；当前采用 `data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json`（`accepted: true`，人工接受）。原始误差、自动评估未通过的 r01 及输入数据保留，默认门限未改。按用户指定，将已保存观察位用于旧占用图，得到盒 2 **F3 基座粗位置 `(368.812, -40.055, 52.407) mm`**，对应槽口上表面中心；[结果 JSON](data/localization/box2_f3_20261015_saved_observation_r01/box2_empty_slots.json) 保留位姿来源及 `synchronized_capture: false`，复算命令见标定流程第 5.1 节。

## D435 手工图像标定

新增独立工具，完整交互流程、偏移定义和输出目录见 [scripts/calibration/README.md](scripts/calibration/README.md)：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
# 实时点选夹爪中心（仅相机）
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/calibration/record_gripper_center.py
# 指定槽位，实际粗接近后键盘 XY 示教，点选槽下边界中点（会运动）
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/calibration/teach_placement_parallax.py F3
```

中心标定点击即冻结；视差示教先 D/A、W/S 微调基座 XY（默认每步0.5mm，Z/RPY固定），空格采静止配对图后点击目标下边界中点，确认后 Enter 保存；R 重新取景，Q/Esc 退出。标定版本在 `data/calibration/image_servo/`，每次图像证据在 `output/runs/calibration/`。第一项只采图；第二项有独立的双码粗接近和人工 XY 示教流程及配置，不调用 `run_slot_approach.py` 的运行入口。保存的是人工对准的图像参考，后续自动伺服仍需显式加载。

## 标记平面Z=−37mm独立试验

保持槽面Z=0、双码XY和尺寸、全部槽坐标、手眼与默认−35mm配置不变。试验文件为 `data/geometry/dual_aruco_zminus37/`，使用独立配置：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py G5 \
  --coarse-only --config config/run_profile_zminus37.yaml
```

该命令会实际闭爪、到观察位/粗位置并打开40mm后采图，只有槽面中心投影，不做伺服或闭爪下降。省略试验配置即恢复原−35mm版本。对7组历史图片重新求双码PnP、使用当时实际法兰位姿离线复算，−37mm相比−35mm使近景v增加约6.04～6.25px，即更向下；不能把增大高度差当成向上修正。离线对比图及summary在 `output/tests/marker_plane_height/20261017_163813_547711_minus35_vs_minus37/`。本次未操作硬件，试验值不是实测几何的新确认。

## 中心偏移门限与近景投影诊断（2026-10-17）

下边界左右交点的平均横坐标与搜索中心的偏差门限，已由0.2个槽距改为**0.5个实际槽中心间距**，不是槽口净宽的一半。检测在按实际槽距校正为80px/槽的图像中判断，当前等效门限40个校正像素；`global_options.maximum_centre_error_pitch: 0.5` 保存到检测JSON。超过半槽距仍拒绝，拟合质量、缺边、槽宽、跳变及其他检查不变。

基于7张粗位置原图作离线分析，以拟合下边界按槽净宽回推中心后，预测点纵向偏低约32～48原图像素（0.63～0.93槽距）。这依赖“该边属于指定槽的Z=0内下沿”假设，不是人工真值，不能据此直接减一行。敏感性与原始数值在 `output/tests/projection_bias/20261017_162628_014106_cross_pose_sensitivity/summary.json`，未改手眼/架体几何。

观察位计算 `T_base_rack=G_observe·E·P_observe`，再投回同一观察相机时 `(G_observe·E)^-1·T_base_rack=P_observe`，手眼E会抵消，因此观察图拟合准确不能独立验证手眼。近景用 `(G_now·E)^-1·G_observe·E·P_observe`，E误差才显现。另需核对标签平面到格栅上沿的实际高度差：当前两码同处Z=-35mm，槽面Z=0；标记PnP拟合本身不能检验这35mm。以H2为例，外参相机X轴旋转试算+1°会使近景v约变化-22px；槽面模型高度+1mm会使v约+3px。两者均可能产生同量级偏差，现有图片不足以唯一归因，应通过已知物理点的多姿态观测与标记/格栅高度实测分开验证。

## 观察位闭爪、到位再张开（2026-10-17）

主流程夹爪顺序已改为：**先闭合至0mm → 到观察位采图 → 保持闭合完成粗接近 → 到位张开40mm并验证 → 采集近景/提取下边界/伺服 → 对准成功后闭合12mm → 下降至法兰185mm**。闭合或张开失败不会继续后续步骤。配置新增 `observation_gripper_width_m: 0.0`，`gripper_width_m: 0.040` 仍为近景检测/伺服开度。

`--observe-only` 结束时保持闭合；`--coarse-only` 到粗位置后打开40mm，采投影图即结束。独立人工视差示教配置保留原流程。命令、速度、PD参数和最终演示高度不变。

## 下边界搜索恢复（2026-10-17）

自动伺服已撤掉H2示教推导的下边界搜索偏移。每次停稳采图后，直接按当前粗投影及既有 `boundary.lower_anchor_row_offset: 0` 调用原全局侧边/下边界检测器，保留原预处理、拟合与拒绝门限。没有新增上移或扩大搜索范围。示教只决定PD期望点 `(340,334)+(-1,+26)=(339,360)`，不再决定检测搜索区域。原始示教记录和历史运行证据不改写。此前下文关于“从H2人工点击转移搜索位置”的描述已由本更新替代。

## 只粗接近并投影槽面中心（诊断模式）

用于检查不同槽位在粗位置的几何投影，不执行边界检测、PD伺服、后续12mm闭爪或185mm下降：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py G5 --coarse-only
```

更换 `G5` 即可测试其他盒2空槽。**会实际运动到观察位和粗位置**，两段速度30%，粗接近开度40mm，法兰Z仍193mm。保留双码、空槽、路径预检和到位反馈检查；本模式不读取视差示教参考。完成后保存并显示原图上的黄色十字，表示选中槽在**架体坐标Z=0槽口上表面**的几何中心预测，绝不是Z=15mm试管顶部，也不叠加H2示教的下边界搜索偏移。槽号/物理对应关系仍需人工核对。

每次运行先在观察位用新图求ID4＋ID3联合PnP；粗位置和每次伺服采图不重新检测标记求PnP，而是用实际法兰反馈及手眼外参转移观察位架体位姿：

```text
T_base_rack = T_base_flange_observe · T_flange_camera · T_camera_rack_observe_PnP
T_camera_now_rack = inv(T_base_flange_now · T_flange_camera) · T_base_rack
```

当前槽口Z=0中心在此矩阵下转换为相机坐标，再按内参投影。架体从观察到近景不能移动，手眼误差会影响跨位姿投影，即使观察位投影本身准确。

输出目录：`output/runs/slot_approach/<时间>_box2_G5_coarse_projection_execute/`。查看 `target_view/projection/target_overlay.png`（投影图）、`projection.json`（像素和当前变换）；到位原图、实际法兰反馈及内参在 `target_view/current/`，观察位双码来源在 `observation/` 和 `rack_pose.json`。总报告 `operation=coarse_slot_projection`，`projection_only` 明确记录Z=0及跳过伺服/演示。失败保留证据并沿用保持/清理。

注意：**只有加 `--coarse-only` 才是此诊断模式**；不带该参数仍会执行完整伺服与闭爪下降。不可与 `--observe-only` 或观察位离线回放混用。

## 速度、实时画面与对准后演示动作（2026-10-17 最新更新）

运行命令不变，`scripts/run_slot_approach.py H2`（更换槽号即可）现在执行：**观察位30% → 粗接近30% → 40mm开度下PD伺服20% → 确认对准 → 夹爪闭合到12mm → 固定对准后的实际XY/RPY，下降到法兰Z=0.185m**。观察/粗接近速度原为10%，伺服原为3%。下降速度配置为20%；法兰从名义193mm下降到185mm，实际起点由反馈读取，记录最终反馈。这是会真实移动机械臂的演示动作，不是软件仿真；不张开释放、不抬回、不自动回零。

实时窗口默认启用（`servo.live_preview: true`），在主线程显示D435原始640×480图像，工作线程运行运动/检测。单个后台线程持续采集同一台相机，检测从该流取得新的带时间戳图像；不重复创建相机流水线。画面叠加：

- 黄色十字：固定夹爪中心；红色十字：带示教偏移的期望下边界中点。
- 绿色十字/连线：最近一次停稳采图检测点及到目标的误差；青色段：该次检测的下边界端点。
- 阶段、槽号、轮数、像素误差、发送XY毫米数、速度、连续无响应计数、最近实测法兰XYZ和开度。
- 检测结果年龄：运动时绿色标记来自上一张静止图，明确标为 `last stationary sample`，不是当前帧实时检测；底图持续更新。

**Q/Esc/关闭实时窗口会请求停止**，等当前工作线程结束并完成保持/相机/CAN清理后关闭；不会在命令仍运行时丢弃工作线程。未连接桌面时，运行前可在独立设置中把 `servo.live_preview` 改false，仍保存逐轮图像/报告；显示窗口创建失败时不会启动硬件。正常结束后保留原来的最终伺服静态结果图窗口，显示的是闭爪下降之前的对准采样。

`placement_demo` 参数位于 `config/slot_approach.yaml`。仅当伺服结果为 `aligned` 才执行；预检下降路径后，发送12mm闭爪并验证新鲜反馈/位姿/开度，再发送保持XY/RPY的竖直下降指令，按现有运动到位门限验收。闭爪、预检或下降失败会保留失败阶段并执行主流程的保持/清理。开启演示但关闭伺服属于无效配置。

本次运行目录新增 `placement_demo.json`（动作顺序、起始/目标/最终法兰位姿、开度、状态及错误）；`run_report.json.placement_demo` 同步记录结果。关闭 `placement_demo.enabled` 可仅做图像对准。独立人工示教脚本的速度和动作未改。

## 当前放置 PD 伺服（2026-10-17，使用已保存 H2 示教）

`run_slot_approach.py <槽号>` 现在默认执行“双码观察/粗接近 → 停稳拍照 → 下边界检测 → PD XY 微调 → 再停稳拍照”，完成对准后现按上节闭爪并下降到185mm；不释放、不按压。独立 `scripts/calibration/teach_placement_parallax.py` 不会执行此自动伺服。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py H2
```

**会实际运动。** 沿用仓库的路径预检/现场安全检查要求；本次代码只做离线验证（全量317 passed、2 skipped），未操作实机。目标须为盒2当前空槽，观察位同帧 ID4＋ID3。只需更换最后的槽号。运动前固定并验证示教 JSON、夹爪中心、图像/内参及实际配对反馈的来源；启动后全程使用一个相机和 CAN 所有者。

- **开度旧值12mm，新值40mm**，修改位置为 `config/slot_approach.yaml.gripper_width_m: 0.040`，粗接近和自动伺服都保持40mm。法兰Z仍193mm、RPY仍 `[π,0,-π/2]`，粗接近速度30%、伺服20%。独立人工示教配置保留12mm以复现现有示教；完整抓放的其他开度参数未在本次修改。
- 已保存的固定夹爪中心 `(340,334)` px、对准偏移 `(-1,+26)` px，因此期望下边界中点是 `(339,360)` px。误差 `e = 检测下边界中点 − (夹爪中心 + 示教偏移)`，不是要求两个可见中心零偏移重合。
- 现有H2示教开度是12mm，原始记录不改写。按本次要求，配置 `reuse_reference_at_changed_width: true` 显式沿用到40mm，运行记录标记 `width_transfer_unverified: true`。假设对称开合不改变夹持轴的固定像素参考；该开度迁移尚未用实物验证。重新做40mm参考后可关闭此选项，要求严格开度一致。
- 图像检测直接复用当前全局左右各一条最优侧边＋下边界求交取中点的方法；搜索提示来自当前槽面粗投影，使用原 `boundary.lower_anchor_row_offset: 0`，不再加入H2示教推导的搜索偏移。控制误差始终来自图像实测；示教偏移只用于PD期望点，槽号与物理口沿仍需独立核对。

### PD 与停稳采图

每轮收集滚动静止反馈窗口，再选窗口内的真实颜色帧配对；窗口跨度至少0.8秒。静止检查为窗口平移范围≤0.5mm、旋转范围≤0.005rad、关节范围≤0.002rad，同时检查反馈新鲜度和相机时间配对。不要求到达上一条目标；在未到达目标但已经停住的位置也可采图。10秒仍无有效静止配对则停止，不用运动中的图片继续纠偏。

不使用图像雅可比或深度反解。固定安装下直接应用像素PD与符号轴映射：

```text
e = measured_lower_midpoint_uv - [339,360]
pd = Kp * e + Kd * (e - previous_e) / dt
base_delta_X = -pd_v
base_delta_Y = -pd_u
```

`Kp=0.04 mm/px`、`Kd=0.005 mm·s/px`；D项不允许反转P项方向，恢复动作后重置D历史。轴映射基于当前固定RPY及手眼安装方向，改变相机安装/姿态需重新核对。单步幅值默认限制0.5～4mm，距粗接近点总XY半径≤20mm。每条命令在当前实际位置上生成，固定Z/RPY，经IK/限位/连续路径预检后以20%速度发送线性命令，**不等待精确到位或做逐步到位超时判定**。后续用实测反馈与新图像决定下一步。

### 不响应、回退与结束

- 比较下次静止实测XY与上次发令前实测XY。沿指令方向的位移小于 `max(0.10mm, 上次指令位移×15%)` 视为未响应，下一次PD步长乘1.8（仍≤4mm），重置D历史；连续4次未响应终止并请求保持。不会因视觉误差不变而无限发送同样小步长。
- 接近目标且刚才的修正响应不足时，视觉误差突然反向会触发停稳复测。连续两帧支持同一方向后才再次发送超差修正。
- 接近目标时，若像素误差对应的 P 项已小于或等于最小步长，放置伺服只发送最小步长，避免把小误差的修正放大后跨过目标。
- 有实际位移，但误差比上轮增大超过 `max(2px, 上轮误差×25%)` 时，发送朝上一步**实测位置**的回退命令（仍单步≤4mm）；回退也不等精确到达。最多2次回退，回退无响应或反复变差则终止。
- 2026-10-17 版本的二维误差门槛为1.5px。连续3帧新图均满足且中心最大两两距离≤1px才报告 `aligned`；确认期间不发送运动命令，保存放置位前复核。最多40轮、180秒。错槽嫌疑（检测点相对随相机运动更新的搜索先验跳变>18px）、检测拒绝/缺边、反馈异常、Z/姿态/开度偏离、超范围/IK失败均停止，不使用诊断中点代替有效检测、不自动换槽。
- 图像筛选通过仍不代表物理放置成功。检测器原有 `slot_identity_verified=false`、`plane_verified=false` 保留；运行结果仅表示按示教参考完成图像对准，物理结果 `unverified`。

结果仍在 `output/runs/slot_approach/<时间>_box2_<槽号>_execute/`。每轮 `servo/step_000/` 保存 `current/` 原图/内参/反馈、`projection/`、`boundary/` 中间图及结果、`servo_overlay.png`（绿：检测点，黄：夹爪中心，红：期望目标）。总记录 `servo/servo_report.json` 保存全部像素误差、实测位移、PD目标、步长放大和回退；`run_report.json` 保存引用与最终状态。正常结束保持位置；失败请求健康新鲜反馈下的位置保持，释放相机/CAN，不自动回零或失能。

## 粗接近基础记录与输出目录（自动伺服更新见上节）

指定盒 2 目标空槽，一条命令完成双码粗接近、到位采图和下边界中点检测。**会实际移动机械臂**；参数只有目标槽号。运行前按下文完成现场与设备检查：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py F3
```

只需把 `F3` 换成目标槽。位置参数模式等价于 `--slot F3 --execute --show-target`，结束释放相机/CAN 后显示检测图。仍要求观察位同帧 ID 4＋ID 3，8 角点联合求位姿；到位近景不需要看见码。到位先投影目标先验，再调用当前 `slot_global_sides`：Gray＋CLAHE＋锐化，无内容 MASK；左右每侧仅选一条质量合格且评分最高的全局直线，与下边界相交，在校正平面取中点后映回原图。沿用本批粗预测靠近下分割边的搜索提示 `boundary.lower_anchor_row_offset: 0`，不是普遍的中心到边界换算。

检测结果保存到本次目录 `target_view/boundary/`：`boundary.json`、`overlay.png`、`support_points.png`、`rectified.png`、`processed_signal.png`。`run_report.json.target_boundary` 含原图像素 `midpoint_uv`、端点、状态和拒绝原因。拒绝时有效中点为 null，保留诊断拟合，运行报告 `failed`；不自动改选相邻槽或继续纠偏。检测通过也只代表当前图像证据筛选通过，槽号/物理口沿尚未独立确认，`servo_ready=false`。这是关闭 `servo.enabled` 时的单次检测行为；自动伺服开启时的行为见上节。

**夹爪中心定义已核对：**此粗定位入口的中心是配置中的名义工具点：法兰局部 `[0,0,0.113] m`，无横向偏移、无额外旋转，由实际法兰反馈计算 `p_TCP = p_flange + R_base_flange · offset`。它没有从图像检测两指并取中点，也不把画面中心当夹爪中心。113 mm 是已有几何约定，代码没有独立 TCP 标定验证；手眼标定只确定相机与法兰的关系。SDK TCP 偏移保持零。竖直姿态下，法兰 Z=193 mm、TCP Z=80 mm、夹爪开度40 mm（旧值12 mm），粗接近只令 TCP XY 对准几何槽中心；下边界检测点与该三维 TCP 是不同的参考点。

生成文件统一入口见 [output/README.md](output/README.md)：

| 内容 | 目录 |
| --- | --- |
| 实机粗接近、观察 | `output/runs/slot_approach/<北京时间>_box2_F3_execute/`（仅观察为 `_observation_execute`） |
| 实机完整抓放 | `output/runs/full_cycle/` |
| 离线粗接近回放 | `output/tests/slot_approach/<北京时间>_box2_F3_replay/` |
| 模拟抓放记录 | `output/tests/simulation/` |
| 检测对照/锐化/步骤实验 | `output/tests/<实验名称>/<北京时间>.../` |
| 已有检测实验归档 | `output/tests/slot_detection/slot_corner_experiments_20261016/` |
| 旧的其他测试结果 | `output/tests/legacy/` |
| 文档导出 | `output/docs/` |

每次新运行用新目录，时间精确到微秒，并带盒号、槽号、模式；标准入口自动选路径，调试时可用 `--output` 指定新目录。`data/` 保留标定、几何、示教等输入；`datasets/` 保留固定原图数据与代码快照。已将历史结果整理到新目录，旧 `results/...` 及数据集 `experiments/` 留兼容符号链接，保留历史 JSON、来源引用和字节哈希；不重命名历史证据文件。迁移映射及逐文件 SHA256 在 `output/migration_manifest.json`。历史代码快照保持原样，独立运行快照仍可能按其原约定输出到 `experiments/`；仓库当前脚本的默认输出使用上表。

## 1. 已固定的流程和参数

- 视觉对准高度 0.195 m；下降 16 mm 后名义闭爪高度 0.179 m。
- 最终 XY 误差 ≤3 px，按 640×480 原图计算；TAPIR 是实机跟踪后端。
- 抓取开度 30 → 13 → 7 mm；放置张开 20 mm。
- 根据目标槽的实际 XY/RPY 记录竖直放置；0.229 m 接近，0.207 m 开始慢速末段，0.204 m 释放。
- 释放、抬离、空夹爪闭合后执行一次预设短行程按压，不判定是否完全落座。
- 不执行原多批确认、持管复检、D415 X/D435 Y 放置纠偏、双路终检、落座及终态库存复核；异常不自动回源重试。
- 任务结果 `completed` 仅表示动作序列完成，`physical_outcome` 保持 `unverified`。库存为 `commanded` 预期状态。

三项后续建议仍独立保留在 [pending_checks.md](docs/history/pending_checks.md)，没有接入正式流程。

## 2. 离线运行

优先通过本地脚本运行，避免与 V1.6 同名 Python 包互相覆盖：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 scripts/v4.py simulate --source E3 --target C4
```

成功输出包含 `status: completed` 和任务目录。模拟后端不会导入或连接 CAN、RealSense，也不加载 TAPIR；它验证流程和坐标约束，不代表模型或实机效果。模拟点位、路径和库存仅写入 `data/simulation/`，不会覆盖实测文件。

查看有效参数与来源：

```bash
python3 scripts/v4.py show-config
```

查看已有任务、检查图像能否读取；以下路径换成程序实际输出的任务目录：

```bash
python3 scripts/v4.py replay output/runs/full_cycle/实际任务目录 --output output/tests/v4-replay.json
python3 scripts/v4.py rebuild-index output/runs/full_cycle
```

带 `--model /绝对路径/center.onnx` 的 `replay` 可在保存的腕部图像上重新推理中心；输出到另一个文件，不改变原任务证据。

GUI接入两观察位完整抓放流程，跟踪方法默认 `lk`，也可选择原有 `tapir`。使用与 V1.6 相同的双10×10槽位选择方式：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
./scripts/run_visual_servo.sh --physical
```

点击左侧盒1抓取槽、右侧盒2放置槽，设置观察/接近/运输、抓取伺服、放置伺服速度，然后点击“开始抓放”。启动窗口不连接设备；physical 后端点击开始后会实际运动。省略 `--physical` 为纯界面模拟，不连接相机或CAN。

在 `physical` 后端点击 **随机连续纠偏**，程序每轮先到观察位1更新两盒占用，
随机选取盒1有管槽和盒2的空槽。盒2目标只从 B～K 行中选，B 行仍检查 A 行邻槽。
目标及其架内前、后、左、右相邻槽都必须识别为空，
架边只检查实际存在的相邻槽。每次抓取并返回观察位1后，先在视觉伺服保存的 XY 上叠加一次随机偏移并试插，
随后回视觉伺服位置试插。视觉位置或微调后的试插到达终点且 J2、夹爪双通道就绪、全程未报警时，
程序接受该试插终点作为松爪前的候选位置。如果视觉位置仍受阻，等悬空位的微调提示出现，在 GUI 窗口按
`W/A/S/D` 或方向键微调 XY，`+/-` 改步长，`Enter` 开始试插，`Q/Esc` 停止。也可点击微调按钮。
接受试插终点后，程序在实测位置松爪并垂直抬升。在 GUI 查看腕部图像，确认管子位于指定槽后才执行一次闭爪按压。
回撤到同一高度后记录最终落座判定，再返回观察位复核占用。

盒2复核有管后自动开始下一轮。无合格组合时正常结束，复核不明确或流程失败时结束本次连续任务，
运行中可点击“停止”。每支试管的训练数据保存在 `output/insertion_training/episodeN/training/`，
编号从 1 开始。成功、失败和停止的轮次均保留原始记录，路径记录在对应 `episodeN/run_status.json`。
用 `config/observation2_cycle.yaml` 的 `insertion_capture_mode: routine` 采正常插入，
用 `induced_offset` 采随机偏移与恢复。详见 [整组原始数据说明](docs/insertion_teaching.md)。
任务结束后可点击「删除上次连续纠偏记录」，确认后把最新一轮及关联的原始记录移到回收站。
下一轮接着现存的最大编号继续，删除最新一轮后可以复用该编号。
同高度训练比较用每次试插前名义 Z=220 mm 的腕部图像、实测法兰位姿和夹爪开度，
在 `samples.jsonl` 用 `obstruction_outcome` 标记受阻或到终点未报警。
纠偏回归用受阻退回停稳后的同高度观测作为输入，标签是成功重插前的 XY 减去退回后的实测 XY。
各次试插都保留完整下降数据。受阻样本的训练导出另附到触发时的反馈截取。
放置视觉伺服每步采图的关节停稳跨度上限为 0.003 rad，实际采图策略随帧记录保存。

左侧“跟踪方法”可在任务开始前选择 `lk` / `tapir`，运行期间锁定。也可通过启动参数明确指定：

```bash
# 金字塔LK＋逐帧运动预测＋每5帧尝试异步管口检测（默认）
./scripts/run_visual_servo.sh --physical --tracking-method lk
# 保留原有TAPIR接近和失效重建
./scripts/run_visual_servo.sh --physical --tracking-method tapir
```

LK使用固定实验基线：窗口21、maxLevel=3、相似变换、前后向误差上限1.5px、至少4个有效点。
在观察位2依据ID4投影寻找管口，提取圆环真实角点；运动中每帧使用时间间隔和上次运动预测。
每5个相机帧尝试提交一次管口检测，检测线程忙时跳过本次请求，不积压任务。
检测结果在源帧重新提取角点，再沿保留的原始帧追赶到当前帧才交接；检测拒绝或追赶失败保留现有有效LK。
LK自身丢点、相机丢帧、结果超过250ms或记录失败时停止并保持；不自动退回或切换TAPIR。
检测使用管口外观和当前跟踪先验，不加入槽位身份约束。

到达193mm粗位置后，停止LK并保持，再以新采集的静止RGB/实际反馈配对进行原有30mm、13mm两阶段实测管口XY伺服。
**「开始抓放」在伺服完成后会继续下降抓取、扫码、放置和按压**。仅对准可以使用独立的 `scripts/test_periodic_lk_alignment.py`。
跟踪高位和末段接近仍各20%，TAPIR回退仍20%；观察/运输和XY伺服速度保留各自设置。
本次接入完成离线模拟验证，尚未进行GUI光流完整抓放的实机验证。

LK跟踪叠加图显示在GUI检测图窗：青色椭圆和中心为光流传播结果，黄色点为当前保留的角点；它们不作为人工真值。
每次尝试目录含 `lk_protocol.json`（算法参数和代码哈希）、`lk_summary.json`、`tracking.jsonl`、`vision/`叠加图。
`lk_capture/`保存从观察位2初始化到粗位置交接的连续原图、帧号/时间及检测/纠偏/失败事件，复用同一个相机采集线程；失败也保留已写数据。
新增失败事件保存每个点的前后向误差和去留，便于区分计算过期和特征丢失。

点击“到观察位1 / 更新占用”可独立刷新：先闭合空夹爪至0mm，按GUI的观察速度直接MoveJ到观察位1，采集新的D435图像和反馈，用ID4＋ID3定位两盒后重新检测全部200个槽位。两盒均检测完成才刷新网格，带复核标记的结果显示灰色。此操作不依赖所选源槽/目标槽，也无需等待TAPIR加载；与抓放共用任务互斥及停止按钮。完成后机械臂停在观察位1；报告、原图、双盒投影和占用叠加图保存在 `output/runs/gui_observation_refresh/<北京时间>/`。simulation模式只演示按钮操作，不改变真实占用。

选择TAPIR后才后台加载权重、初始化CUDA并以合成图预热，右上角显示加载、GPU就绪或失败状态；默认LK无需加载TAPIR或等待GPU。
TAPIR预加载线程常驻，后续视觉跟踪也在同一个GPU线程执行。选择TAPIR的实机任务仍要求模型已就绪，每次任务只重建查询点及因果状态，不重复加载和预热。
日志为 `seeding_current_target_on_preloaded_gpu` 和 `current_target_seed_ready elapsed=...`，报告保留 `persistent_gpu_owner`、`gpu_preload_thread_id` 与 `worker_thread_id`。原接近阶段的新图跟踪确认与失效回退重建继续保留。

2026-10-21排查实机报告发现，旧版虽标记 `model_preloaded=true`，但在新线程建立目标时仍耗时7.36/7.48秒。改为常驻GPU线程后，用相同实机保存图像离线初始化两次，耗时0.080/0.106秒；模型位于 `cuda:0`。证据在 `output/tests/persistent_gpu_preload/20261021_165756_427839/validation.json`，该测试没有连接机械臂或相机。

希望减少TAPIR单步计算时间时，可启动256速度模式：

```bash
./scripts/run_visual_servo.sh --physical --tracking-method tapir --tapir-input-size 256
```

此参数仅覆盖当前进程的TAPIR网络输入尺寸；原始D435、手眼/ArUco、17个查询点、椭圆检测和示教目标仍沿用原值。省略参数沿用320配置，GUI右上角显示实际输入尺寸。官方实现对320/288输入使用256基础尺度及额外的高分辨率细化；256输入省去额外尺度。RTX5070Ti上的两张已保存观察图、每图20次静态更新，320的单步总耗时中位数41.37ms、256为21.92ms，纯跟踪引擎吞吐约24.0与44.4次/秒。结果在 `output/tests/tapir_speed/20261021_174152_301961/benchmark.json`。这只是离线静态速度/重复性检查，不证明动态目标身份正确；整机更新率仍受相机30Hz和其他程序开销影响。较低输入尺寸会减少小管口的图像细节，需结合实机跟踪内点和恢复次数比较。

2026-10-21读取的“扫码位姿”保存在 `data/scanning_pose.json`，其关节角、法兰XYZ/RPY、夹爪实际开度及原始反馈来源完整保留；历史原件在 `data/calibration/scanning_pose/20261021_163403_462878/`。本次采集33组静止CAN反馈，仅连接读取，没有使能或运动。扫码位姿为独立点位，不替换观察位1或观察位2。

顺序为：观察位1 → 盒2空槽视觉伺服并保存实际放置位 → 观察位2重新ID4 PnP → 所选方法跟踪接近粗位 → 30mm与13mm两次抓取对准 → 下降抓取、抬升 → **保持夹持直接MoveJ回观察位1** → 扫码位J6旋转、编号入库 → 持管回观察位1 → 盒2保存位放置 → 观察位1采新图复核。抓取沿用已示教参考、内圈椭圆检测和193mm伺服高度；放置沿用原下边界PD对准。GUI与命令行共用 `workflow/observation2_cycle.py`；启用扫码的完整模式需GUI接收编号。

放置下边界拟合的RMS阈值按操作员要求放宽为2px（透视校正图像素），K行端点拟合和最终下边界检查共用该阈值；外侧边界独立端点检测参数继续沿用原值。

与 V1.6 的区别：当前固定盒1抓取、盒2放置；只连接腕部D435，第二图窗显示最近一次检测的原测量帧；不使用V1.6预设的试管编号库存。灰色槽表示尚未确认，占用来自本次观察；红色有管、白色空槽。停止按钮或Esc请求取消并保持，不自动松爪或重试。运行中禁止再次启动和更换槽位。

GUI实机结果保存在 `output/runs/episodes/<北京时间>_box1_<源槽>_to_box2_<目标槽>/attempts/attempt_001/`，包含放置位、抓取伺服记录、持管返回观察位1记录、放置复核及总报告。模拟结果在 `output/tests/episode_demo/`。GUI代码为 `visual_servo/interface/cycle_gui.py`，任务桥接为同目录 `cycle_controller.py`。本次已完成离线流程和界面检查，未操作硬件。旧逐槽示教入口继续保留独立使用。

## 3. 实机输入准备

本项目使用 **Piper X / v189 / can0 / 1 Mbit/s** 的直接 `pyAgxArm` 接口。相机固定为腕部 D435 `801212071416`、侧视 D415 `211622069098`，640×480@30 FPS。D415 只服务示教预览和记录，不参与放置纠偏。

现有环境可使用 `../../scripts/python.sh V4`，其中已有 Torch、TAPNet、ONNX 和 ONNX Runtime。TAPIR 检查点位于本子项目的 `models/causal_bootstapir_checkpoint.pt`。V8 校验 `config/run_profile.yaml` 的文件哈希，因此保留该配置中的旧路径，由 `Config.path()` 解析到本地权重。新管口模型需要单独训练，不能将旧持管分割权重改名使用。OpenCV 需包含 `aruco`/AprilTag 检测接口。

### 3.1 架体几何

2026-10-16 已加入右侧 **ArUco ID 3**，左侧保持 **ID 4**。两个盒子及标记使用原盒 1 架体坐标系，全部 200 个槽中心、65 mm 间隔及盒 2 的 `(0,190,0)` mm 原点偏移保持原值。当前几何位于 `data/geometry/dual_aruco/`，运行配置的 `observation.rack_geometry_path` 已指向其中的 `rack_geometry_m.json`；旧 `data/rack_geometry.json` 保留给旧观测、占用和粗定位记录按原哈希复现。

| 实测项 | 当前值 |
| --- | --- |
| 槽净宽 / 槽距 | 12.095 / 12.545 mm |
| 架体外尺寸 | 125 × 125 mm |
| 两盒槽区边缘净距 / 原点偏移 | 65 mm / 盒 2 相对盒 1 为 `(0, 190, 0)` mm |
| ArUco 字典 / ID / 黑色码边长 | `DICT_4X4_50` / 左 4、右 3 / 均为 52.5 mm |
| 标记平面 / 槽平面 | Z = −35 / 0 mm |
| 管口平面 | 格栅上沿以上 15 mm，即 Z = +15 mm；名义管轴通过槽中心 |
| 检测角点对应物理角点 | ID 4：BR → BL → TL → TR；ID 3：TL → TR → BR → BL |

导入会把毫米转为米，保留全部 100 个槽的身份、标记角点顺序及原文件哈希；不会改写原始测量文件。有效配置已选 `observation.backend: aruco`。当前两盒内参来自本次保存图对应的 `camera_intrinsics.json`，序列号为 `801212071416`、分辨率 640×480，畸变系数全零；这是图像内参，不是手眼外参。重新采图时应使用新图对应内参复核投影。

双盒导入命令见下文。盒 1 成功输出为 `Imported rack rack_10x10_125mm for box 1: 100 slots`。原生米制文件仍受支持，每个文件描述一个架体：

- `rack_id`、`box_id`。
- `slots_m`：100 个槽的三维中心，行 `A B C D E F G H J K`、列 1～10，无 I 行。
- `tube_mouth_height_m`：管口高于格栅上沿的实测距离，沿架体 +Z；管口定位需要此字段。毫米源文件对应 `rack.tube_mouth_height_mm`，当前为 15。
- `tags`：标记 ID → `corners_m`，四个角按检测器解码后的角点顺序，单位 m。当前两盒条目都包含 ID 4 和 ID 3，归一化保留各自角点顺序；毫米源文件以 `aruco` 表示本盒主标记、`additional_aruco_markers` 保存另一标记。
- 可选 `camera.matrix`、`camera.distortion`：与当前成像模式相同的实测内参/畸变。
- 若使用学习角点后端，还需 `keypoints_m`：物理语义点名 → 三维坐标。

规则槽位表可调用 `observation.geometry.regular_slot_table(origin, row_vector, column_vector)` 生成，行列方向由实物定义。槽距与夹爪示教用的槽净宽分开。

`observe` 使用保存图像，不连接机械臂。标记与槽平面共面时使用单应矩阵；不共面时需要相机内参和三维点。不能直接把盒侧面标记的平面变换用于盒顶。

#### 当前双标记几何与角点定义（2026-10-16）

当前五个必要文件集中在 `data/geometry/dual_aruco/`：

| 文件 | 内容 |
| --- | --- |
| `box1_geometry_mm.json` | 盒 1 的 100 槽，主标记 ID 4，附加 ID 3 |
| `box2_geometry_mm.json` | 盒 2 的 100 槽，主标记 ID 3，附加 ID 4 |
| `rack_geometry_m.json` | 当前程序读取的双盒、双标记米制几何 |
| `coordinate_definition.png` | 原点、轴向、全部槽号、8 个标记角点及高度示意 |
| `layout_reference.jpg` | 用户提供的安装照片，仅用于核对 ID 与解码方向 |

沿原俯视方向：TL 为 X 小/Y 小，TR 为 X 小/Y 大，BR 为 X 大/Y 大，BL 为 X 大/Y 小。用户确认左右完全对称，故关于 Y=157.5 mm 的平面镜像：`(X,Y,Z) → (X,315−Y,Z)`。这是推导安装坐标的镜像关系，不是机器人旋转矩阵。两块黑码距各自槽区最近边缘均为 46.25 mm，中心分别为 `(12.5,-72.5,-35)`、`(12.5,387.5,-35)` mm。

| OpenCV 角点 | 左 ID 4：`(X,Y,Z)` mm | 右 ID 3：`(X,Y,Z)` mm |
| --- | --- | --- |
| P0 | BR `(38.75,-46.25,-35)` | TL `(-13.75,361.25,-35)` |
| P1 | BL `(38.75,-98.75,-35)` | TR `(-13.75,413.75,-35)` |
| P2 | TL `(-13.75,-98.75,-35)` | BR `(38.75,413.75,-35)` |
| P3 | TR `(-13.75,-46.25,-35)` | BL `(38.75,361.25,-35)` |

![完整坐标定义](data/geometry/dual_aruco/coordinate_definition.png)

照片实际解码得到 ID 3、ID 4。尺寸、位置和高度来自已确认几何及对称关系，没有使用这张手机照片拟合毫米尺寸，也没有套用 D435 内参投影手机图。普通 `observe` / `project-boxes` 会合并当前可见的已知标记角点求解同一架体位姿；仅见任意一块码也可使用其已知安装关系。原 `capture-rack-observation` 的单标记同步采样接口仍按指定 ID 记录，这两种观测形式保持明确区分。

**粗接近主流程现已严格使用双码联合求解。** `run_slot_approach.py` 要求同一帧中 ID 4、ID 3 各出现一次，以两码共 8 个角点联合 IPPE＋LM 求 `T_camera_rack`，逐码检查重投影 RMS（默认各 ≤1 px），不平均两个单码位姿。双盒投影、占用 ROI、基座粗位置和到位目标先验共用这一矩阵与来源哈希；缺码、重复码、布局不一致或误差超限时终止后续接近。只读双码采样可用 `capture-rack-observation --joint`；默认单码入口和圆点板手眼标定继续独立保留。

#### 两盒坐标、两个投影高度与文件组织

两盒共用**盒 1 的 A1 槽左上角**为原点；X 沿 A→K 向下，Y 沿 1→10 向右，Z 向上。盒 2 的槽区左边缘为 Y=125+65=190 mm，两盒的槽中心为：

```text
盒 1：X = 6.0475 + 12.545 × r；Y =   6.0475 + 12.545 × c；Z = 0
盒 2：X = 6.0475 + 12.545 × r；Y = 196.0475 + 12.545 × c；Z = 0
r = 0..9，依次对应 A B C D E F G H J K；c = 0..9，对应列 1..10；单位 mm。
试管顶部：保持每个槽的 X/Y，只将 Z 改为 +15 mm。
```

65 mm 是槽区**边缘**净距；盒 1 A10 与盒 2 A1 的中心间距为 77.095 mm。当前两盒共享 ID 4、ID 3 的原坐标系定义，文件的 `coordinate_frame.relative_placement` 记录两盒位置关系；任一盒子或标记相对位置变化后必须更新几何。

以下是 2026-10-15 整理的历史观测文件；当前几何使用上一节的 `dual_aruco/`，历史运行几何保留原字节和哈希。后来增加的 `saved_observation_pose.json` 仍保存旧图对应的 2026-10-14 位姿。`mm` 是架体三维坐标的毫米单位，`pixels` 是原图二维像素，`overlay` 是对应的标记图；`boxes` 表示同时包含盒 1 和盒 2。

```text
data/
├── geometry/
│   ├── box1_geometry_mm.json                 # 盒 1 原始实测几何，内容保持不变
│   ├── box2_geometry_mm.json                 # 盒 2 几何，沿 +Y 平移 190 mm
│   └── boxes_layout_top_view.png             # 双盒坐标和编号俯视核对图
├── rack_geometry.json                       # 旧观测绑定的单标记几何快照
├── observation_20261014_01/
│   ├── wrist_original.png                   # 原始拍摄图，640×480，未绘制标记
│   ├── camera_intrinsics.json               # 该图使用的相机内参与畸变
│   ├── boxes_slot_top_z0mm_pixels.json       # Z=0 槽位顶部，双盒共 200 点
│   ├── boxes_slot_top_z0mm_overlay.png       # 对应槽顶标记图
│   ├── boxes_tube_top_z15mm_pixels.json      # Z=15 mm 试管顶部，双盒共 200 点
│   └── boxes_tube_top_z15mm_overlay.png      # 对应管顶标记图
└── occupancy_20261014_01/
    ├── box1_red_occupancy_settings.json      # 仅绑定本图盒 1 的红色识别参数
    ├── box1_red_occupancy.json               # 盒 1 占用识别结果
    └── box1_red_occupancy_overlay.png        # 盒 1 识别标记图
```

库存、工具、槽位反馈和路径等运行文件仍保持原位置。旧单盒投影、重复放大/并排图、投影审计中间文件及已停用的 FastSAM 结果已从上述工作目录清理。清理前的可恢复快照保存在 `/tmp/v4-projection-cleanup-xq6hp65b/before_cleanup.tar.gz`；它不是运行依赖。

两个投影 JSON 的结构一致，用 `boxes["1"]["slots_px"]["A1"]` 或 `boxes["2"]["slots_px"]["A1"]` 取点，值为浮点 `[u_px, v_px]`。像素原点在图像左上角，u 向右、v 向下；坐标及标记图均为原始 640×480 尺寸。文件记录高度、每盒点数、图像内点数、输入文件相对路径和 SHA256，避免同名槽号跨盒混淆。**Z=15 mm 文件为每个槽轴线上方的名义管顶投影，空槽也有点，不代表检测出 200 根试管。**

重新导入几何（已有配置已完成导入）：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py import-rack \
  data/geometry/dual_aruco/box1_geometry_mm.json --box 1 \
  --camera data/observation_20261014_01/camera_intrinsics.json
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py import-rack \
  data/geometry/dual_aruco/box2_geometry_mm.json --box 2 \
  --camera data/observation_20261014_01/camera_intrinsics.json
```

用保存原图检查新版几何，输出到新目录以保留历史记录及哈希，不连接相机或机械臂：

```bash
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py project-boxes \
  data/observation_20261014_01/wrist_original.png \
  --camera data/observation_20261014_01/camera_intrinsics.json \
  --output output/tests/dual_aruco_old_image_review_01
```

结果目录已经存在时，确认需要重新生成后可加 `--overwrite`；该选项只替换同名四个投影结果。历史记录绑定的文件继续保留原值。两张图均以绿色标盒 1、青色标盒 2，标题注明高度。`observe --box 1/2 --plane grid/mouth` 仍可输出单盒表供调试，正式核对统一使用 `project-boxes` 的双盒文件。

当前 400 个点均位于图像内；旧盒 1/盒 2 槽顶投影及盒 1 管口投影与新文件对应部分逐点一致。两种高度共用相机输入及标记对应关系，只改变名义点的 Z，没有叠加颜色识别的 (+5,+3) px 采样偏移。**实图仍可见投影残差，尚未通过独立实测控制点验收。** 架体/像素坐标也不等于机器人基座坐标，空夹爪自动对准和实际关节/TCP 建档仍待实现。

#### 在观察位采集新图并核对投影

`config/run_profile.yaml` 的 `survey_seed` 已更新为 **2026-10-16 19:37:50（上海时间）** 实际反馈：

```yaml
joint_rad: [0.084351763, 1.411098700, -1.955658880, 1.534196772, 0.055187311, 0.053476888]
tcp_pose: [0.267577000, 0.020676000, 0.500557000, -2.471473487, -0.010105456, -1.562593279]
gripper_width_m: 0.0
```

完整精度、源时间戳、26 组稳定反馈和旧观察位保存在 `data/current_observation_pose.json`。本次连接 Piper X / v189 / can0 / 1 Mbit/s，读取 `get_joint_angles()` 与 SDK 法兰 XYZ/RPY；控制器保持 TEACHING_MODE，未叠加 TCP 偏移。CAN TX 从 0 保持为 0，没有运动、使能、复位或夹爪指令。旧图的 `saved_observation_pose.json` 仍绑定旧位姿；当前位姿记录没有配对相机图像。

由操作员按现场流程把机械臂停在观察位，退出其他占用 D435 的程序，确保画面同时包含完整 ID 4、ID 3 和两盒。以下采集命令只打开腕部 D435，不连接 CAN；使用新的目录，避免覆盖旧观察图：

```bash
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py capture-observation \
  data/observation_20261016_01
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py project-boxes \
  data/observation_20261016_01/wrist_original.png \
  --camera data/observation_20261016_01/camera_intrinsics.json \
  --output data/observation_20261016_01
```

采集输出 `wrist_original.png` 和 `camera_intrinsics.json`；随后生成同名规范的两份 JSON 和两张标记图。当前已确认标记黑色码边长 52.5 mm、低于格栅上沿 35 mm、管口高于格栅 15 mm。运行观察阶段的管口 ROI 也使用名义管口平面，缺少实测高度时报 `mouth_height_missing`；倾斜或偏心试管仍需管口模型定位。

核对 Z=0 投影时，应对照真实格栅上沿，不能点击槽底、管口或高于格栅的外框。下一步需要至少 12 个分布在两盒各处的真实格栅上沿内部交点及其三维坐标，以 8 个点估计姿态、另 4 个检验投影。单个 ArUco 约 0.096 px 的角点拟合误差不能代替整盒检验；独立交点校准尚未实现为 V4 CLI。

投影验证后，再更新运行几何的当前相机内参，完成第 4 节管口中心标注/训练、第 3.2 节工具按压几何及[设计方案第 3.4 节](docs/history/plan.md)自动对准建档。新的基座粗定位可通过下述手眼标定与同步观察取得；图像投影不能单独推断机器人坐标。

#### 红色阈值：检测每个槽位是否有试管

`detect-occupancy` 使用原始图和 Z=15 mm 管顶点表，在每槽附近的小圆形 ROI 内统计 HSV 红色比例。双盒文件必须明确 `--box 1` 或 `--box 2`；传入 Z=0 文件会被拒绝。检测不加载模型权重，FastSAM 实现及历史中间结果已移除。

| 参数 | 当前盒 1 样本值 / 含义 |
| --- | --- |
| 红色色相 H | OpenCV 0～179 标度，`0～12` 或 `168～179` |
| 饱和度 S / 亮度 V 下限 | `80 / 40` |
| ROI 半径 | 局部最近槽距的 `0.30` 倍，约 5.6 px |
| 占用阈值 | ROI 红色比例 `>= 0.50` |
| 本图盒 1 ROI 偏移 | 管顶投影点向右 `5 px`、向下 `3 px` |
| 临界判断 | 距 0.50 阈值不超过 0.10，提示 `near_threshold` |

通用代码默认偏移 `(0, 0)`。本图盒 1 参数保存在 `data/occupancy_20261014_01/box1_red_occupancy_settings.json`，绑定图像、双盒点表 SHA256 和盒号，不能套用于盒 2 或其他图。迁移设置前已确认新旧盒 1 管顶坐标完全一致；这个偏移只移动采样 ROI，没有修改投影坐标，也不代表相机或机械臂标定。

复现当前源盒结果（输出目录必须是新目录）：

```bash
env -u PYTHONPATH python3 scripts/v4.py detect-occupancy \
  data/observation_20261014_01/wrist_original.png \
  --points data/observation_20261014_01/boxes_tube_top_z15mm_pixels.json --box 1 \
  --settings data/occupancy_20261014_01/box1_red_occupancy_settings.json \
  --output output/tests/red_occupancy_review_01
```

上一批盒 1 结果是 `box1_red_occupancy.json` 与 `box1_red_occupancy_overlay.png`，均在 `data/occupancy_20261014_01/`。迁移后复算仍为 **73 个占用、27 个空槽、0 个未知**。绿圈表示占用、蓝圈表示空槽、橙色表示未知；白色十字是原投影点。保存的 JSON 包含每槽红色比例、采样位置、判断、输入哈希及全部有效参数。

**最新双盒结果：`data/occupancy_20261015_01/`。** 目录日期表示检测日期；输入仍是 `observation_20261014_01` 原图及更新后的双盒 Z=15 mm 点表，没有重新采图。盒 1 为 **73 占用、27 空槽**，盒 2 为 **15 占用、85 空槽**，合计 **88 占用、112 空槽**，未知和临界提示均为 0。盒 1 沿用独立绑定的 (+5,+3) px 采样偏移，盒 2 使用 (0,0) px；盒 2 占用 ROI 红色比例为 83.8%～100%，空槽为 0～2.8%。

归档按“盒号＋检测方法＋内容”命名，`boxes` 表示双盒共享结果：

| 文件名（N 为 1 或 2） | 内容 |
| --- | --- |
| `boxN_red_occupancy.json` | 单盒 100 槽判断、红色比例、采样位置和输入哈希 |
| `boxN_red_occupancy_settings.json` | 单盒独立设置，绑定原图、点表和盒号 |
| `boxN_red_occupancy_overlay.png` | 单盒占用标记图 |
| `boxN_red_occupancy_comparison.png` | 原图与单盒检测放大对照 |
| `boxN_red_occupancy_slots.png` | 带槽号、YES/NO 和红色比例的逐槽图 |
| `boxes_red_occupancy_overlay.png` | 双盒同时标记的总览图 |
| `boxes_red_occupancy_mask.png` | 两盒共享的整张原图红色二值图 |
| `boxes_red_occupancy_summary.json` | 双盒统计、槽位清单、输入批次及所有输出的相对路径索引 |

查看 [双盒总览](data/occupancy_20261015_01/boxes_red_occupancy_overlay.png)、[汇总 JSON](data/occupancy_20261015_01/boxes_red_occupancy_summary.json)、[盒 1 逐槽图](data/occupancy_20261015_01/box1_red_occupancy_slots.png) 和 [盒 2 逐槽图](data/occupancy_20261015_01/box2_red_occupancy_slots.png)。在新的调试目录复现两盒：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
for box in 1 2; do
  env -u PYTHONPATH python3 scripts/v4.py detect-occupancy \
    data/observation_20261014_01/wrist_original.png \
    --points data/observation_20261014_01/boxes_tube_top_z15mm_pixels.json \
    --box "$box" \
    --settings "data/occupancy_20261015_01/box${box}_red_occupancy_settings.json" \
    --output "output/tests/red_occupancy_20261015_box${box}_01"
done
```

命令仍在每盒独立的新输出目录生成 `occupancy.json`、`overlay.png`、`comparison.png`、`red_mask.png`、`slot_sheet.png` 供调试；上表是本次归档后的统一命名，重跑时更换输出末尾编号。增加 `--slots A1 B3 F1` 可只导出指定槽，仍使用所选盒完整点表计算槽距。新图省略旧 `--settings`，按实图检查采样位置与阈值。偏移和半径受半槽距约束；越界或像素不足时输出 `unknown/null`，不会误报为空。

颜色、光照、遮挡或投影偏移变化后需重新核对。当前阈值只在该样本检查过，未测独立图像准确率；视觉结果单独保存，不改写 `data/inventory.json`，不作为精确管口中心或训练真值。

#### 眼在手上标定与盒 2 空槽粗定位

完整步骤、变换定义、采样要求和可复制命令见 [标定流程](docs/handeye_calibration.md)。入口为：

| 命令 | 用途 |
| --- | --- |
| `handeye-capture-gui` | 实时 D435 图像与 4×11 圆点板 RGB 三轴；空格采集、R 重采选中组，自动编号/计数、恢复继续采集 |
| `handeye-capture` | 单次采集圆点板与实际法兰反馈；与盒体 ArUco 配置独立 |
| `capture-rack-observation` | 单次采集原有 ArUco ID 4 与实际法兰反馈，供空槽基座定位 |
| `handeye-solve` | 至少 15 个不同姿态，建议 20～30 个；每第五个样本留出验证 |
| `handeye-check` | 使用至少 5 个新姿态独立验证，不重新拟合 |
| `locate-empty-slots` | 导出盒 2 空槽 Z=0 中心；`--slot F3` 指定槽，配合 `--observation` 或 `--saved-observation-pose` 及已接受外参输出基座坐标 |

交互采集入口（在 V4 目录、图形桌面终端执行）：

```bash
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py handeye-capture-gui \
  data/handeye/circles_session_01
```

手眼标定使用独立的 `config/handeye_target.yaml`：4×11 非对称圆点、排距/错位 18 mm、同排间距 36 mm、直径 14 mm。画面显示 44/44 圆心、原点 0 及 X 红、Y 绿、Z 蓝坐标轴。盒体定位的 DICT_4X4_50 / ID 4 / 52.5 mm ArUco 及安装几何保持原样。停稳后按 **空格/S** 保存新组；右侧显示已采集数量及列表。按 **R** 重采选中的组，默认最近一组；成功后才替换，旧版保存在 `.retakes/`，失败不增加计数。按 **Esc/Q** 退出，之后可重开同一目录继续编号。完整重采使用新会话目录。求解前需关闭窗口；采样检查和单次命令一致，未发送运动或使能指令。

输出链为 `T_base_flange · T_flange_camera · T_camera_marker · inv(T_rack_marker)`；盒 2 的 +190 mm 偏移和标记的 −35 mm 高度已由实测几何计入。`selected.base_xyz_m` 需要通过验证的外参，以及同张原图的配对反馈或明确绑定该图的 `--saved-observation-pose`。新观察图需要重新投影、检测占用，不能与旧占用照片混算。

已保存现有照片的 [85 个空槽及相机系坐标](results/box2_coarse_20261015_01/box2_empty_slots.json)、[CSV](results/box2_coarse_20261015_01/box2_empty_slots.csv) 和 [槽顶候选图](results/box2_coarse_20261015_01/box2_empty_slots_overlay.png)。默认候选 A2 的相机系 XYZ 约 `(66.6, -50.8, 416.8) mm`，基座坐标保留 `null`；选中空槽只是粗定位，不替代目标槽自动视觉对准或工具 TCP 建档。

#### 双盒观察、占用检测与指定槽 TCP 粗接近

独立脚本为 [scripts/run_slot_approach.py](scripts/run_slot_approach.py)，参数位于 [config/slot_approach.yaml](config/slot_approach.yaml)。当前七步流程：到最新保存观察位 → 新图及实际法兰反馈 → **ID 4＋ID 3 的 8 个角点联合 PnP 与双盒投影** → 双盒 HSV 占用及盒 2 指定空槽基座 XYZ → 按 TCP XY、固定法兰高度粗接近 → 到位配对采图、投影选中槽，再检测下边界中点。到位后现已接入上节的PD视觉对准；仍不执行完整抓放/按压，也不改写库存或逐槽示教记录。

**当前运行坐标约定：**113 mm 按法兰局部 `+Z` 指向夹爪，TCP 与法兰坐标轴无相对旋转；竖直向下沿用 RPY=`[π,0,-π/2]`（度为 `[180,0,-90]`，`R=Rz Ry Rx`）。TCP 相对法兰的偏移在脚本中计算，SDK 的 TCP 偏移保持零，避免重复补偿。本次双码改动未执行实机接近。

```text
p_TCP = p_flange + R_base_flange · [0, 0, 0.113]
竖直向下：R · [0, 0, 0.113] = [0, 0, -0.113]
目标：TCP.XY = 槽中心.XY；flange.Z = 0.193 m
因此：TCP.Z = 0.080 m；夹爪宽度 = 0.040 m（旧值0.012 m）
```

槽面 XYZ 会完整保存；槽面 Z 用于描述实体位置，不替换用户指定的法兰高度。以旧图 F3 为例：槽面约 `(368.812,-40.055,52.407) mm`，目标法兰 `(368.812,-40.055,193) mm`，目标 TCP `(368.812,-40.055,80) mm`，TCP 比槽面高约 27.593 mm。实机运行会从新图重新计算 XY。

先只检查观察位和投影时，运行下面命令（会实际移动到保存的观察关节位，30% 速度）：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --execute --observe-only
```

`--observe-only` 不需要指定槽号。停稳采图后，使用 ID 4＋ID 3 联合 PnP，在原图分别绘制槽面 `Z=0 mm` 和管口层 `Z=15 mm` 的投影点（盒 1 绿色，盒 2 青色，不显示每槽文字）。这里 Z 属于盒体几何坐标系。结果自动保存在新的 `output/runs/slot_approach/<时间>_observation_execute/`，包括原图、实际反馈、内参、`rack_pose.json` 和 `projection/boxes_*_overlay.png`、对应像素 JSON。此模式在投影后结束，不检查占用、不执行槽位接近、不调整夹爪宽度；结束或失败均不急停、不失能。失败保留诊断原图；码不全时不输出有效双码投影。

已有有效观察目录也可用 `--replay-observation <目录> --observe-only` 重新生成纯点位图，全程不连接设备。

双码观察需要两个码同时完整入镜。可先由操作员将机械臂停在保存的观察位，使用只读入口采一组图像与反馈；该命令只采集，不移动或使能机械臂：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/v4.py capture-rack-observation \
  data/observation_dual_aruco_20261016_02 --joint
```

成功后使用该目录离线回放占用、坐标和整条模型路径；回放不分配相机或 CAN：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --slot F3 --replay-observation data/observation_dual_aruco_20261016_02
```

历史 `observation_20261014_01` 仅有 ID 4，新版双码主流程会明确拒绝，不能用它冒充双码回放。采样失败时保存 `frame.json`、原图和内参用于检查，不生成有效 `sample.json`。两个码均需清晰且处于同一帧；观察位的单独反馈文件不包含图像，不能证明码已入镜。

按仓库要求先在 RViz 或禁用执行器条件下检查运动；现场确认 Piper X / v189 / `can0`、腕部 D435 序列号 `801212071416`、两盒与标记固定关系及工作区，关闭其他相机/控制程序（含 `realsense-viewer`）。完整实机运行并显示标记图的命令为：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --slot F3 --execute --show-target
```

启动前验证实际相机与手眼参数匹配；然后无复位使能并以 30% 速度移动到保存的观察关节位。原图使用当前实测法兰反馈，后续保持一个相机所有者和一个 CAN 连接。规划先检查全部笛卡尔段的 IK、关节限位及连续性，再将夹爪调整到 40 mm（旧值12 mm），经默认法兰 Z=250 mm 运输平面到目标上方，最后竖直下降到法兰 Z=193 mm。模型路径未包含环境碰撞认证；到位检查使用新鲜静止反馈，分别核对物理 TCP XY、法兰 Z、朝向和夹爪宽度。

正常返回 `status: completed` 后保持最后位置与使能状态。失败、`Ctrl+C` 或 `SIGTERM` 会结束后续步骤，在健康、已使能且反馈新鲜时请求当前关节位置保持，再关闭相机、CAN 通信及互斥锁。程序不发送急停、失能、复位或自动回零指令；没有可用反馈时会记录无法请求保持的原因，硬件自身故障保护不被屏蔽。

实机到位检查通过后，`[6/7]` 使用同一个相机所有者和 CAN 连接，在当前位置重新配对采图/反馈。`target_view/current/` 保存原图、内参和 `frame.json`，`target_view/projection/` 保存 `target_overlay.png`、`projection.json` 及目标先验。随后 `[7/7]` 检测下边界中点，终端输出预测像素、检测状态/中点及检测图绝对路径。黄色叉是几何预测，绿色十字是诊断中点，是否通过须看状态；有效中点只在 candidate 时给出。若预测点在画面外或相机后方，保留结果并报告 `failed`，不自动搜寻或移动纠偏；原地拍摄或写入失败也沿用原失败保持/清理流程。

`--show-target` 在运行结束、相机/CAN 清理后显示保存图，按 Esc/Q 或关闭窗口退出；关闭窗口不回零或失能。无桌面环境时仍保存图片并打印路径，省略该选项即可只保存。每次执行都重新到观察位采集并计算所选槽，结果目录按北京时间自动区分，可重复执行同一命令；测试其他目标只需更换位置参数槽号（或兼容的 `--slot`），被判断占用或未知的槽会在接近前拒绝。普通 `--replay-observation` 没有到达位配对图像，因此明确跳过第 6 步，不生成模拟到位照片。

结果默认按北京时间创建到 `output/runs/slot_approach/<时间>_box2_<槽号>_execute/`（回放到 `output/tests/slot_approach/`）；可用 `--output` 指定新目录。包括 `observation/`（实机双码同步采样）、**`rack_pose.json`（双码共同位姿、8 角点、逐码误差及图像/内参/几何哈希）**、`projection/`（两种高度双盒投影）、`occupancy/box1/` 与 `occupancy/box2/`、`localization/`、`target_pose.json`、`target_prior.json`（同步观察时）、`approach_plan.json`、`run_report.json` 及 `target_view/`（实机到位原图、预测及 `boundary/` 下边界检测）。占用、未知或有复核标记的目标槽会终止接近；两盒完整占用报告保留。到位近景不再要求看见标记，继续使用观察位双码得到的基座目标与到位实际反馈投影。

本次运行配置继续使用 HSV 红色阈值和两盒各自采样偏移：盒 1 `(+5,+3) px`，盒 2 `(0,0) px`；原始投影点不改变。历史单码图曾复现 73/27、15/85 的占用/空槽数，该历史图不用于双码验收。新图独立生成占用、ROI 参数和图像来源；双码求解与观察位变化后的实图采样偏移仍应以新叠加图核对，可在独立配置 `occupancy` 中调整。单独运行 `detect-occupancy` 的默认零偏移行为保持不变。

#### 粗接近后：只投影选中的目标槽（步骤 1、2）

入口为 `scripts/project_target_slot.py`。只需要观察阶段的整盒变换和选中槽的三维中心，不为 100 个槽逐一建立位姿。`T_base_rack` 是共享几何坐标系的一次定位；已有占用检测仍保留双盒报告。

步骤 1 复核观察位的同步图像/实际法兰反馈、手眼外参、几何和空槽来源，保存单槽 `target_prior.json`。新的实机粗接近流程也会在感知完成后自动保存此文件。历史 `synchronized_capture: false` 观察位记录不用于此入口。

步骤 2 在当前粗位置静止采图并读取实际反馈，不要求画面中有 ID 4。用 `inv(T_base_flange_now · T_flange_camera)` 将目标槽面基座 XYZ 转到当前相机，再投影到原始颜色图。没有运动、使能、夹爪、复位或回零命令；采集结束释放相机和 CAN。不要与其他相机或控制程序并行使用。

下面命令明确选用本次盒 2 F3 观察记录，目标槽取该文件的 `selected`，输出目录必须是新的：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/project_target_slot.py \
  --localization results/slot_approach/20261016_144233_654904_box2_F3_execute/localization/box2_empty_slots.json \
  --capture-current --output output/tests/target_projection/new_F3_view_01
```

只保存步骤 1：将 `--capture-current` 换成 `--prior-only`。离线回放步骤 2：将它换成 `--frame results/target_projection/20261016_box2_F3_01/current/frame.json`，仍使用新输出目录；离线模式不创建相机或 CAN 对象。

输出包括 `target_prior.json`、`current/{frame.json,wrist_original.png,camera_intrinsics.json}` 和 `projection/{projection.json,target_overlay.png,target_prior.json}`。状态为 `in_frame`、`outside_frame` 或 `behind_camera`；图像外不会裁剪成边界上的假目标，后方点不输出像素。只有预测点位于图内才画黄色十字，`visually_verified` 始终为 `false`。

2026-10-16 15:00（北京时间），以 Piper X / v189 / can0 和 D435 `801212071416` 完成原地只读采集：盒 2 F3 槽面中心为 `(369.475,-39.487,51.801) mm`，当前投影为 `(368.314,292.778) px`，19 个静止反馈样本与图像配对，最近反馈偏差约 10.68 ms。结果位于 `results/target_projection/20261016_box2_F3_01/`，离线回放得到相同像素。

该槽粗接近命令的 TCP Z=80 mm、法兰 Z=193 mm，均不是槽面 Z=51.801 mm；TCP 目标只在 XY 上对应槽中心。投影使用原始槽面 XYZ，不能用机械臂到达位置替代。盒体、基座、相机安装关系需从观察时起保持固定；此步骤未检测移动、遮挡或错槽，局部格栅匹配与自动视觉对准仍待实现。

#### 离线验证：下边界＋左右侧边截断取中点

`scripts/review_slot_boundaries.py` 只读取已经保存的到位原图、相机内参和投影记录，不创建 RealSense/CAN，不修改运行脚本或标定。它利用当前几何近似校正格栅透视，屏蔽红色管体和过暗区域，分别拟合下分割边与两个侧边，再以交点截取整条下边界；中点在校正平面中计算并映回原始 640×480 像素，**不是剩余可见线段的中点**。

本批图片明确使用“粗预测点附近是下分割边”作为离线搜索提示（`--lower-anchor-row-offset 0`），不把它当作普遍的槽中心到边界换算，也没有独立确认槽号。初版采用可见下分割边的亮→暗跃迁及两侧朝槽内的灰度跃迁，尚未证明它们对应实测 Z=0 的同一物理口沿。所有结果都带 `review_required=true`、`slot_identity_verified=false`、`plane_verified=false`、`servo_ready=false`。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/review_slot_boundaries.py \
  --check-perturbations --output output/tests/slot_boundary_review/new_review_01
```

省略 `--run` 会处理 `output/runs/slot_approach/` 中全部带到位原图/投影的记录；可用一次或多次 `--run /完整运行目录` 指定样本。输出目录必须是新的。每个样本输出 `boundary.json`、`overlay.png`、`rectified.png`、`usable_pixels.png`，选用扰动检查后另有 `perturbations.json`；总目录输出 `summary.json` 和 `contact_sheet.png`。青色为拟合线，绿色为通过当前证据门限的候选截断边及中点，橙色为被拒绝的诊断拟合，黄色叉为原粗预测。拒绝时有效 `midpoint_uv/endpoints_uv` 为 `null`，可能的拟合仅保留为 `diagnostic_*`，不能作为有效目标使用。

2026-10-16 现有 8 张原图结果保存在 `results/slot_boundary_review/20261016_04/`：

| 槽号 | 单张原图结果 | 4 项人工图像扰动中保留候选的次数 |
| --- | --- | --- |
| J9 / J6 | 两侧交点及下边界候选通过 | 各 4/4 |
| J2 / B9 | 原图候选通过，但部分侧边证据接近门限 | 3/4、2/4 |
| E8 | 两侧边有效支持有较长中断，拒绝 | 0/4 |
| B6 | 左侧边支持不足，拒绝 | 1/4；接受状态敏感 |
| B2 / E5 | 下边界及部分侧边证据不足，拒绝 | 各 0/4 |

扰动仅为亮度 ×0.8/×1.2、轻微模糊 sigma=0.6 和加性噪声 sigma=1；在原图及扰动均保留候选时，最大中点变化约 0.12 原图像素。这是同一张图的算法敏感性实验，**不是实际视频抖动、定位准确率或 4/8 实机成功率**。尤其不能忽略 J2/B9/B6 的接受状态变化。尚需真实连续帧、槽号复核和物理口沿定义验证，才能考虑接入视觉伺服。

#### 离线对照：下边界约束＋局部左右下角检测

新增 `observation/slot_corners.py`，由 `review_slot_boundaries.py --method corners` 调用。它复用原下边界、透视校正及遮挡掩码，在下边界两端的小窗口产生 Shi–Tomasi 候选并做亚像素细化，检查向槽内的短横边和向上的短侧边；不要求完整侧边拟合。左右配对还要满足同一下边界、邻域位置及槽净宽约束；多个会产生不同端点的近似等分候选会拒绝。保存的实测角点与投影约束到下边界的最终端点分开记录，不用槽宽补全缺失角点。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/review_slot_boundaries.py \
  --method corners --compare-sides --check-perturbations \
  --output output/tests/slot_corner_review/new_review_01
```

2026-10-16 的 14 张图（原 8 张＋新增 C2/F3/G2/G5/E7/D4）结果位于 `results/slot_corner_review/20261016_01/`。每组除 `boundary.json`/`overlay.png` 外，还有 `side_baseline.json/png`，直接对照同一原图的长侧边法。蓝灰框是角点搜索窗口，粉色点为通过局部检查的单角点响应，不代表配对有效；绿色表示通过单图检查的角点对及截取边界，橙色是被拒绝的诊断配对。`new_samples_contact_sheet.png` 仅显示新增 6 组，`contact_sheet.png` 显示全部 14 组。

| 方法 | 14 张原图中的候选数 | 原图及全部 4 项人工扰动均保留候选 |
| --- | --- | --- |
| 长侧边＋下边界 | 5：J2/J9/B9/J6/G5 | 3 |
| 局部角点＋下边界 | 4：B6/J6/C2/G5 | 0 |

局部角点法补出了 B6/C2，但 J2/J9/E8 等格栅交汇区域出现多个响应；B9/F3/G2/E7 等局部证据不足；D4 的可用点配对间距与槽净宽不符，拒绝输出。新增 6 组只有 C2/G5 原图形成候选，且未通过全部扰动。当前实现**没有证明比长侧边法更稳定，不建议直接替换或接入伺服**。这只是候选可用性对照，不是准确率、实际视频抖动或物理成功率。

局部角点的侧边亮暗极性可能随塑料高光/阴影变化，检测的是可见格栅交汇响应；目前未证明它始终对应同一个物理槽口内沿。所有输出继续标记槽号、平面未独立验证且 `servo_ready=false`；本批下边界搜索提示与上一实验相同。71 个唯一输入文件哈希未变，没有连接相机/CAN、修改手眼外参或接入运动脚本。

#### 当前实验入口：独立数据集＋三种无 MASK 图像信号

已整理的独立文件夹为 [datasets/slot_corner_experiments_20261016](datasets/slot_corner_experiments_20261016/README.md)。共 15 张不重复到位原图：14 组主脚本记录及 1 组独立 F3 配对采集；排除 1 份相同图像的回放。包含对应观察位原图、目标槽粗预测像素及架体/相机/基座 XYZ、相机内参、实际反馈/时间戳、手眼/架体几何、变换与校正矩阵、独立代码快照和待人工标注文件。包内运行仅使用相对路径，已验证整体移动后可运行，不依赖 ROS、CAN、RealSense 或旧结果路径。

**当前边界/角点检测默认去除内容 MASK**：不按红色或暗像素排除区域，不做掩码膨胀/腐蚀；只保留图像真实范围和局部搜索窗口。旧的有 MASK 结果是历史实验，代码的显式 `content_mask=True` 仅用于归档复现测试，不参与本次三路比较。

三路从同一原始 RGB 输入、使用相同几何窗口/角点门限：

1. Gray → CLAHE。
2. 有符号 B−R → 固定映射 `(B−R+255)/2` → CLAHE，避免 uint8 下溢或逐图归一化。
3. HSV → 连续红色抑制（保留全部像素，此路不再额外加 CLAHE）。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 \
  datasets/slot_corner_experiments_20261016/run_experiments.py --check-perturbations
```

自动在包内 `experiments/` 新建北京时间目录；支持 `--sample C2`、`--output experiments/新的名称`、编辑 `experiment_config.json`，修改代码后可加 `--allow-code-changes`，仍校验固定输入。`--verify-only` 检查包内数据；本包有 189 个固定文件通过检查。详情见包内 README。

本次结果为 `datasets/slot_corner_experiments_20261016/experiments/three_methods_no_mask_01/`：打开 `index.html` 可逐图查看三列完整原图标记；每样本保留各方法 JSON、信号图、原始 RGB 标记副本及 `comparison.png`，另有分页 `overview_*.png`、`results.csv` 和 `summary.json`。不覆盖原始 PNG。

| 信号方法 | 15 张中的单图候选 | 原图及 4 项人工扰动均通过 |
| --- | --- | --- |
| Gray＋CLAHE | 5 | 2 |
| B−R＋CLAHE | 2 | 0 |
| HSV 连续红色抑制 | 3 | 1 |

全部样本尚无人工真值，`labels.json` 中真实槽中心、角点和下边界中点均为 null。粗预测不能当作真值，候选数不是准确率；B−R 会改变对比度/边缘极性，表格反映的是相同检测器及固定参数下的效果。此次未接入运动。完整套件 **209 passed、3 条原有 ONNX warnings**，包含不调用内容掩码形态学、带符号通道差、连续红色抑制、原图保持、文件夹迁移及三路原图输出测试。

Gray＋CLAHE 的九步诊断图位于包内 `experiments/gray_clahe_stages_01/index.html`。新增锐化对照位于 `experiments/sharpening_no_mask_01/index.html`：在 CLAHE 后增加反差锐化 `clip(S+a*(S-Gaussian(S, sigma=1)),0,255)`，保持随后高斯平滑、角点窗口及所有筛选阈值不变；无内容 MASK。每样本四列比较 a=0/0.5/1.0/1.5，三行分别显示处理信号、真正检测输入、原始 RGB 上的检测标记，另存完整原图标记及逐图数值记录。

| 锐化强度 a | 下边界检查通过 /15 | 单图角点配对候选 /15 | 原图及全部 4 项扰动均通过 /15 |
| --- | --- | --- | --- |
| 0（原流程） | 14 | 5 | 2 |
| 0.5 | 15 | 6 | 1 |
| 1.0 | 15 | 3 | 1 |
| 1.5 | 15 | 4 | 1 |

轻度锐化增加部分弱边界的支持，但未改善本批角点配对的扰动通过表现；J2 三档锐化仍因组合歧义被拒绝，B6 则出现更多有效竞争组合。不把锐化设为默认。15 张原流程及全部扰动与原实验重放一致，189 个固定文件前后校验通过；原始数据和冻结代码不修改。此对照不代表人工真值准确率或真实视频稳定性。

复现实验（输出目录必须是新目录）：

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/review_slot_sharpening.py \
  --dataset datasets/slot_corner_experiments_20261016 \
  --baseline datasets/slot_corner_experiments_20261016/experiments/three_methods_no_mask_01 \
  --output output/tests/slot_sharpening/sharpening_no_mask_02
```

当前规范化离线入口为 `scripts/compare_slot_endpoint_methods.py`，共同检测实现为 `observation/slot_detection.py`。按以下顺序处理，每步输入输出一致：

1. 原始 RGB＋已保存的单槽几何上下文 → 目标附近 4×4 节距的 320×320 校正 RGB。
2. 校正 RGB → Gray → CLAHE（clip=1.5、4×4 tiles）→ 反差锐化（a=0.5、σ=1）。当前按用户要求统一使用轻度锐化，不据此声称锐化提升了准确率。
3. 锐化信号 → 高斯平滑（5×5、σ=0.8）→ Sobel 水平/竖直梯度。
4. 同一下边界搜索提示和梯度 → 下边界拟合直线及支持率/残差检查。
5. A 路在下边界附近检测 Shi–Tomasi 角点并亚像素细化、配对；B 路在两端附近向上/向下 4～24 个校正像素寻找朝槽口的短侧边，与下边界求交。B 路避开交汇处中心 ±4 像素，左右搜索半宽 19.2 像素，上/下可仅一段有足够支持，但左右两边必须分别有真实图像证据；不由槽宽补全缺边。两路默认采用相同宽度/中心范围和 4 像素、90% 的组合歧义门限。
6. 左右交点/端点 → 校正平面中点 → 逆透视映射回原图像素；不以剩余可见线段中点代替完整跨度中点。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/compare_slot_endpoint_methods.py \
  --dataset datasets/slot_corner_experiments_20261016
```

当前仓库脚本默认在 `output/tests/endpoint_methods/` 下创建新的时间戳目录。支持 `--output 新目录` 和 `--config 参数.json`；配置字段为 `preprocessing`、`boundary_options`、`corner_options`、`local_side_options`。输出记录所有参数，并保存本轮代码快照。现有数据、原始三路信号实验和旧结果保持原哈希；本轮入口统一使用新预处理。

已完成结果：[endpoint_methods_01/index.html](datasets/slot_corner_experiments_20261016/experiments/endpoint_methods_01/index.html)。每张图均保存两列完整原图标记、端点附近上下短边的放大对照、共同预处理中间图、左右局部证据及拒绝原因、4 项人工扰动和精确浮点梯度数组。新旧两路在全部原图及扰动中逐字段核对下边界完全一致，无内容 MASK。

| 端点确定方法（共同 Gray＋CLAHE＋锐化） | 单图候选 /15 | 原图及 4 项扰动均通过 /15 |
| --- | --- | --- |
| 下边界约束＋局部角点 | 6 | 1 |
| 下边界上下短侧边拟合＋求交 | 9 | 8 |

短侧边法候选为 J2/J9/B9/E8/B6/C2/F3（17:08）/G2/E7，其中 E8 未通过全部扰动。B2/E5/D4 缺少足够左侧短边证据，J6/G5/F3（独立采集）因组合歧义拒绝。8 组持续候选在 4 项人工扰动中的最大中点变化约 1.16 个原图像素；不等于独立精度或真实连续帧稳定性。槽号和物理口沿仍需人工确认，搜索提示仍沿用本批粗投影靠近下分割线的先验；保持 `servo_ready=false`，未接入硬件运动。

当前全局侧边入口 `scripts/review_global_slot_sides.py` 已按用户要求改为**左右每侧只输出一条拟合质量合格且评分最高的直线**，直接与下边界求出两个交点及唯一中点；不进行多候选两两配对，不再使用 4 像素/90% 的组合歧义拒绝。内部参数搜索用于找到最佳直线，最终记录每侧仅有一个 `line`。保留单条拟合质量、下边界支持和合理槽宽/中心位置检查，缺边时不填充，槽宽异常时不改选另一组。

最新结果为 [global_sides_single_best_01/index.html](datasets/slot_corner_experiments_20261016/experiments/global_sides_single_best_01/index.html)：15 张原图均通过现有筛选，14 张在原图及四项人工扰动均通过；E5 在变暗/模糊后因下边界支持不足拒绝，原图中点仍为 `(365.05,306.40)`。通过数增加来自选择/判定流程调整，不代表人工真值准确率提高。结果保留每侧唯一拟合、支持点、下边界、交点/中点和所有扰动记录，代码快照可独立重放。新增 2 项回归检查每侧单条输出，以及最优两线槽宽异常时拒绝而不改选其他配对；检测专项 **64 passed**。

全局侧边初版的多候选历史结果见 [global_sides_01/index.html](datasets/slot_corner_experiments_20261016/experiments/global_sides_01/index.html)。沿原图完整高度，在目标左右列带内收集竖直梯度峰，做粗直线投票及迭代加权鲁棒拟合；每图像行最多一个内点、每网格行带限制贡献，要求至少 3 个行带且跨度至少 2 个节距，允许中间有试管/夹爪遮挡。采用绝对梯度适应亮暗反转，无内容 MASK；本轮同时改变搜索范围与梯度极性策略，不是只改变范围的单变量比较。下边界与规范化局部方法逐字段相同。

标记颜色：青线=左侧全局线，品红线=右侧全局线，蓝线=下边界，黄色圆圈/线段=两交点及截取段，绿色十字=首选诊断中点。绿色十字也显示在最终拒绝的样本上；长线经过遮挡处是拟合外推，不代表该处观测到边缘。`support_points.png` 单独显示真实拟合内点，`global_sides.json` 保存候选、支持跨度/行带/残差及竞争配对，另有全高度校正图、处理信号和梯度图。

15 图均生成诊断点对，但仅 J6 通过当前完整筛选，其余 14 图因相邻边缘的组合歧义拒绝。E5 首选交点 `(335.50,306.64)`、`(394.55,306.16)`，校正平面中点映回原图为 `(365.05,306.40)`；两条侧边跨约 9.5/9.3 个节距，行支持率约 85.0%/62.5%，横向拟合 RMS 约 0.84/0.71 校正像素。四项人工扰动中诊断点最大变化约 0.25 原图像素，但始终存在配对歧义，变暗/模糊时下边界支持也不足；不能解释为真实精度或伺服通过。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
env -u PYTHONPATH ../../scripts/python.sh V4 scripts/review_global_slot_sides.py \
  --dataset datasets/slot_corner_experiments_20261016 --sample E5 --check-perturbations
```

省略 `--sample E5` 可遍历全部样本，当前仓库脚本默认写入 `output/tests/global_slot_sides/` 下新的时间戳目录；支持 `--output 新目录`。原始输入及既有结果保持不变，本轮保存独立代码快照。新增 9 项全局测试覆盖远处不连续边缘补足局部遮挡、散乱强梯度鲁棒性、缺边不补全、水平隔板排除、亮暗反转、透视中点及无内容形态学；检测专项共 **62 passed**。

### 3.2 工具与试管几何

工具文件至少包含以下字段，全部使用实际尺寸，不能使用模拟例子替代：

| 字段 | 含义 |
| --- | --- |
| `profile_id / rack_id / tool_id` | 配置、架体和工具身份，与槽记录一致 |
| `contact_offset_tool_m` | 闭爪接触面相对 TCP 的三维向量 |
| `tube_top_z_m` | 预设管顶接触高度，基座坐标 |
| `obstacle_top_z_m` | 邻管/盒体最高障碍物高度 |
| `close_clearance_m` | 抬离后闭爪的几何余量，设计初值 0.010 m |
| `precontact_gap_m` | 接触前间隙，设计初值 0.002 m |
| `end_contact_z_m` | 接触面的按压终点；与管顶的差不能超过 0.003 m |

```bash
python3 scripts/v4.py import-tool /绝对路径/实测工具配置.json
```

导入后在 `config/run_profile.yaml` 设置 `pressing.tool_profile_id`。工具配置中的高度是接触面高度，不是释放 TCP 的 0.204 m；夹爪 1.0 N 也不是轴向按压力。

### 3.3 现有人工调试工具与路径准备

本节说明当前可用工具。正式目标槽建档应由程序完成槽口定位、空夹爪 XY 视觉伺服和反馈自动保存，具体设计见[设计方案第 3.4 节](docs/history/plan.md)；人工点动不是正式方案中的必要步骤。

以下入口会在用户点击界面动作后操作硬件。实机操作前按仓库规范核查 CAN、机型、坐标、工作区域和急停；本次开发没有执行这些命令中的实机动作。

```bash
../../scripts/python.sh V4 scripts/v4.py teach-slot --target C4 --backend physical
```

在界面填写实测槽净宽、架体 ID、工具 ID，点击接近并张开，以 XY 点动完成对位后保存。实际六关节、TCP、开度与源时间戳存入 `data/slot_teaching.json`，各槽及修订共用一个文件。结束示教连接后再开始抓放。

生成该槽的完整低位放置/按压路径：

```bash
python3 scripts/v4.py prepare-routes --target C4 --backend physical
```

此命令使用纯 MDH 数学模型，**不创建 SDK 机械臂实例、不连接 CAN**。多初值 IK 仍使用原限位和 0.5 mm / 0.005 rad 求解容差；低位段保持竖直，逐点延续分支。缓存包含配置指纹，运动配置、点位或工具改变后需重新生成；仅更换结果目录不使路径失效。

仅用模型诊断源槽的接近、下降、抬升和返回路径：

```bash
python3 scripts/v4.py diagnose-reachability --source E3 --output /tmp/v4-e3-reachability.json
```

该命令不操作硬件，失败报告保留目标、失败段和初值结果。当前已在纯模型中求得 E3 路径，但未包含在线 XY 修正或环境碰撞验证。高观察位到远端槽位优先经配置的 0.25 m 平面横移；必要时可配置 `transport.high_waypoints_tcp`。

当前旧源盒 K1 的关节与固定 RPY 并非完全一致，旋转差约 0.083 rad；这不是纯 MDH 与 SDK 的差异。旧角点只用于几何粗定位和求解初值，新逐槽反馈记录单独保存。

### 3.4 实机任务入口

在补全上述几何、记录、路径和中心权重后，设置 `grasp.center_model` 为训练导出的 ONNX 路径：

```bash
../../scripts/python.sh V4 scripts/v4.py run --backend physical --source E3 --target C4
```

默认 `run` 后端仍为模拟；只有显式 `--backend physical` 才创建实机运行。初始化错误也会保存任务摘要。按停止后不启动回源、重新抓取或重试。正常结束先结束任务，再关闭相机/SDK 连接；不要在活动任务期间另开第二个控制程序。

## 4. 管口中心与架体关键点学习

已从 V1.6 历史结果准备 [344 张待复核图像清单](data/mouth_center_review.json)，只引用原始腕部图像，没有复制或改动 V1.6 文件。训练/验证/测试初分为 184/80/80 张，同一日期的全部尝试留在同一组；若多个日期属于同一连续采集会话，应按实际会话调整分组。旧跟踪中心仅显示为橙色提示，不作为标签。

```bash
python3 scripts/v4.py annotate data/mouth_center_review.json
```

重新选择其他历史结果时使用新的输出文件，避免覆盖已完成的人工标注：

```bash
python3 scripts/v4.py prepare-review-corpus /历史结果目录 data/another_review.json --per-attempt 6 --max-per-session 80
```

复核完全部目标点后，再用该清单运行 `train-center`。没有真实标签之前，不会自动训练或生成实机中心权重。

为每个独立采集会话建立标注清单，明确指定所属集合；同一会话不能跨集合：

```bash
python3 scripts/v4.py init-dataset /图像目录/训练会话 data/train_labels.json --session-id session_train_01 --split train
python3 scripts/v4.py annotate data/train_labels.json
```

标注界面在原图点击管口中心，或将当前点明确标为不可见，逐点完成后才能保存为 `reviewed`。手工新建清单默认使用周围 96 px ROI；历史清单保留按局部槽距生成的 ROI。对验证、测试会话重复上述步骤，使用各自 `session-id` 和 `split`，然后合并：

```bash
python3 scripts/v4.py merge-datasets data/train_labels.json data/validation_labels.json data/test_labels.json --output data/center_dataset.json
../../scripts/python.sh V4 scripts/v4.py train-center data/center_dataset.json models/mouth_center --epochs 60 --size 192 --device cpu
```

使用新的空输出目录。输出 `best.pt`、`center.onnx`、对应 JSON 元数据、训练历史和独立测试集误差。训练加入 ROI 平移/缩放；测试使用每图 5 个固定偏移 ROI，同时报告可见点漏检和 3 px 内的检出比例，避免固定输出裁剪中心得到虚假低误差。相同会话或相同图像内容不能跨训练/验证/测试集合。训练必须使用真实复核标签；小样本测试只证明导出和加载协议，不证明 ≤3 px 定位能力。

辅助口沿 mask 可在清单中填写 `rim_mask`，要求原图尺寸一致、非零像素表示统一定义的口沿。中心模型联合学习热图、连续坐标、可见性及可选口沿分割。ONNX 推理使用 CPU，TAPIR 使用现有 CUDA 后端；实际并发帧率需实测。

不能贴标记时，同一训练框架支持语义架体关键点：初始化清单时传入 `--keypoints A1_outer A10_outer K1_outer K10_outer`。标注名称代表物理架体身份，不按屏幕上下左右自动重命名。训练后设置 `observation.backend: learned` 和 `observation.keypoint_model`，并提供对应 `keypoints_m`。

## 5. 文件组织与结果含义

模块的导入路径和实际目录见 [共用模块说明](common/README.md)。V1.6 保持不变，底层驱动与 TAPIR 的迁移来源记录在 `config/migration_sources.json`；没有继续调用旧的 1.7 万行总流程。

每个任务只有一层媒体子目录：

```text
output/runs/full_cycle/任务ID/
  manifest.json
  summary.json
  events.jsonl
  telemetry.csv
  frames.jsonl
  terminal.log
  assets/
```

失败沿用 `recognition/servo/grasp/placement/motion/hardware/operator/unknown` 八类，不按类别增加文件夹。保存首个错误、后续原因链、释放/按压意图、目标和反馈、关键帧及失败前缓存。`index.csv` 可以从各任务摘要重建。主日志/摘要写入异常会在系统临时目录 `piper-v4-recording/` 留下备用 JSON，并在终端给出位置；可用 `recording.fallback_root` 指定另一存储位置。原始识别热图及 ROI 坐标另存无损 NPZ，与图像共用 `assets/`。保存软件源码、模型及几何输入的内容哈希；每次记录使用的槽数据和路径也写入事件。

进程被意外终止后，可恢复中断摘要；活动进程会被跳过，不触发任何运动：

```bash
python3 scripts/v4.py recover-results results
```

人工观察结果可以另行补录，保持原动作状态和首个错误不变，例如：

```bash
python3 scripts/v4.py label-result output/runs/full_cycle/实际任务目录 --outcome failed --category placement --code manual_unseated --note "人工观察：试管未完全入槽"
```

人工标签不会自动恢复库存盘点或成功位姿学习。

`completed` 与实物成功分开；未检测的空抓或未落座不会被伪装成成功标签，成功位姿自动学习暂停。模拟数据始终带 `backend=simulation`，禁止作为实机逐槽记录使用。

## 6. 开发测试

```bash
python3 -m pytest test -q
../../scripts/python.sh V4 -m pytest test -q
```

系统 Python 可以运行基础测试，缺少 Torch/ONNX 时跳过学习导出测试；现有 TAPIR 环境可运行训练导出测试。最新完整测试结果为 **50 passed，3 warnings**，覆盖动作顺序、竖直段、取消/释放后失败、示教资源清理、设备互斥、数据隔离、实际 ArUco/AprilTag API、毫米几何导入、异面投影、相机独立采图清理、纯运动学与 SDK 对照、持续跟踪、标注拆分、ONNX 加载、存储故障和后续清理错误。三条警告来自 ONNX 导出；离线测试通过不代表真实定位精度或实机动作已通过。

实机 SDK 通过现有低层限位、故障与反馈机制运行。新的按压接触参数仍需要现场测量，真实模型、双相机和实机动作尚未完成联合验收。


### 抓取管口联合拟合（2026-10-21 更新）

抓取伺服、跟踪恢复及示教统一使用 `inner_rim_fragments_v2`：汇总多个不连通片段的内侧边缘，
联合拟合一个整体管口椭圆。周界边缘支持率门限为60%，其余尺寸、搜索范围、内外明暗方向和红色证据条件保留；
不使用外圈回退。加载旧示教时，在原始已对准图像上用新方法重新测量参考像素，原始示教记录保持不变。
重启GUI后生效：

```bash
./scripts/run_visual_servo.sh --physical --tapir-input-size 320
```

当前抓取运行恢复TAPIR原始320×320网络输入；重启GUI时使用 `--tapir-input-size 320`。配置默认值也是320×320。

当前跨片段内圈椭圆检测最小弧覆盖为180°（原280°），周界边缘支持率仍为60%。

当前TAPIR回退阈值为有效点数≤15（稳定检查点需≥16个）。放置伺服采图窗口为0.2秒，
仍校验实际静止、反馈时效及图像时间夹持，至少4条反馈；其他采集/标定默认窗口不变。
放置PD增益P从0.00012调整为0.00015 m/px，D从0.000005调整为0.00000625 m·s/px，
用于减少实际收敛步数；最大单步5mm及3px对准公差保持不变。


### 管口引导采样（当前：inner_rim_guided_v3）

每帧候选生成预算1000次：750次采用目标附近多个重叠半径分组、灰度梯度方向软权重和12角度分区的跨区取点；
250次保留普通采样。不同连通片段可以共同支持一个管口。梯度只影响采样概率，不把管口预先限制为圆。
当前检测配置在 `config/grasp_only.yaml` 的 `detector`：中心搜索半径0.48倍槽距，
总体红色支持率≥55%、最弱象限≥15%；周界边缘支持率≥60%、弧覆盖≥180°保持不变。
抓取伺服、TAPIR恢复及示教共用新检测器；启动时在原始已对准示教图上重测参考中心，
原示教文件与夹爪中心标定不改写。检测通过仅表示几何证据满足条件，不等于验证了目标槽位身份。


### 放置伺服的回退响应等待与近目标步长

放置回退后首次静止图未观察到沿命令方向的实际位移时，保持原回退目标及起始反馈，
继续采集新图和实际反馈；最多额外重采4次、等待预算1.2秒，期间不发送新的运动命令，
不放大步长，也不将无响应图像计入连续对准。反馈确认有足够响应后恢复PD；持续无响应仍报错停止。

误差每轴≤6px时倍率上限1.8、PD单步上限1.5mm；进入近目标区、误差向量跨过目标
或进入±3px确认时将倍率恢复1并重置D项。仍要求连续两次对准。
参数位于 `config/slot_approach.yaml` 的 `servo`，抓取独立控制参数不变，采图窗口仍为0.2秒。

默认运动位置到位容差 `config/run_profile.yaml: arm.motion_position_tolerance_m` 已调整为0.002m（2mm）；使用该默认值的位置确认和示教Z锁定同步沿用，姿态容差与视觉像素公差不变。


### 抓取伺服与恢复交接更新

抓取两阶段PD采用P=0.00015、D=0.00000625，静止反馈窗口0.2秒；回退响应等待预算1.2秒、
最多额外重采4次，期间不叠加命令、不将等待帧计入连续对准。每轴误差≤6px时倍率≤1.8，
PD单步≤1.2mm；进入近目标、跨过目标或进入确认时将倍率复位1并重置D项。
30mm先对准、13mm再对准、193mm抓取伺服高度及示教参考不变。

TAPIR重置后的连续清晰帧确认还需等待结果发布到 `RimStream.latest` 才允许恢复运动。
存图和JSON记录位于该发布之后，防止“恢复状态已结束、运动线程却仍读到旧结果”的竞态。
到达粗位置后的管口测量交接使用 `grasp.capture_timeout_s`（当前10秒）作为等待预算；
恢复确认完成后保持机械臂静止，等待新图管口检测完成，不再套用250ms跟踪发布限制。
实测结果发布并确认后才停用TAPIR并进入XY伺服；预测点、旧帧不能满足此交接。
接近运动阶段保留250ms跟踪新鲜度检查，检测异常、测量超时与操作员取消仍会终止任务。
保持正常跟踪0.25秒新鲜度检查；未发布结果的短暂交接宽限也有0.25秒限制。
重置检测使用原有独立预算，不把重置帧当作连续确认帧。


### 微小回退处理

抓取/放置共用响应管理：误差增大触发的回退距离小于0.5mm时，不发送该回退，
倍率复位1并重置D项，额外采集一次新测量后再继续PD；该次不计入连续对准，
不消耗回退次数，仍受总时间/步数限制。参数为 `rollback_minimum_distance_m`。
实际发送的回退按距离判定响应：门限为
`min(原响应门限, max(0.02mm, 15%×回退距离))`，因此0.5mm回退要求0.075mm响应；
零位移仍不算成功，保持原有1.2秒/额外4次等待预算。
参数位于放置 `config/slot_approach.yaml: servo` 和抓取 `config/grasp_only.yaml: grasp`。

## 双观察位兼容界面 / Episode / 重试 / 库存

兼容界面保留双观察位抓放流程。
每次任务及占用刷新独立归档为Episode，图片/报告放在 `attempts/attempt_001/`；有限重试生成新attempt。
实机与模拟库存分开原子保存，重启恢复；不确定槽位保持灰色。历史与失败经验可从GUI打开。
详见 [GUI与Episode操作说明](docs/gui_episodes.md)。

GUI及 `run_observation2_cycle.py --full-cycle` 默认在放置后按压一次，不进行D415侧面判高。
松爪后先抬升30mm，再闭合夹爪，沿用放置XY和姿态下压到法兰Z=0.190m，
随后抬升并回观察位1复核占用。GUI可取消按压勾选，命令行可修改周期配置的
`post_place_press.enabled`；仅对准模式不按压。
参数位于 `config/observation2_cycle.yaml: post_place_press`，记录保存在本次attempt的
`placement_press/`，不需要侧面按压标定文件。详见 [按压流程说明](docs/side_press_setup.md)。

抓取伺服采用“等待停稳 → 获取新图 → 检测管口 → 计算XY修正”，
不再进行A-B或B-C的跨时刻位姿比较。停稳仍使用现有0.2秒窗口；
管口中心仍与拍照时刻的实际反馈配对，保留新帧/超时要求；
发出XY命令前仍读取最新反馈，检查步长、固定Z/姿态、运动范围及IK路径。

当前GUI及V4抓放流程的XY伺服、粗接近及转移使用EAIK＋MoveJ；
抓取下降、夹取后上升50mm、放置插入、松爪后抬升、闭爪按压及退出使用竖直MoveL，默认5%；观察位/稳定帧直接MoveJ。
选择当前关节角附近的合法精确解，每个动作阶段直接MoveJ到终点，不生成或执行中间点；无解时停止，不回退数值IK。
上述竖直运动阶段显式发送SDK MoveL，其余阶段发送MoveJ，不发送MoveP。依赖固定为 `EAIK==1.2.2`。
独立`insertion_teaching.py`装管采集的接近校准和试插下降现使用EAIK连续MoveJ，见下方采集说明；通用GUI保持原运动方式。
详细说明和离线验证命令见 [EAIK全流程](docs/eaik_xy_servo.md)。


## 手工装管、XY微调与循环下降采集

新增[人工纠正插入采集](docs/insertion_teaching.md)：先按现有放置视觉伺服为指定空槽建档，再回观察位人工装管，
一次视觉建档、一次装管后，先在220mm按Enter试插参考XY，并在终点Enter确认（保持夹持）；随后默认自动执行5轮
“半径1～2mm随机偏移试插→参考位恢复试插”，共10次，另加最初参考验证。
人工/自动XY位置调整都在220mm进行，正式试插从220mm直接下降至200mm；参考位恢复仍受阻时才进入220mm键盘纠正。
所有试插受阻后退220mm；在这里WASD手调、自动加噪声或恢复参考XY；250mm仅用于往返观察位。
上述XY调整统一采用EAIK＋MoveJ，保持当前实测Z/RPY；发送前采样检查路径高度偏差≤0.1mm、姿态偏差≤0.02rad。
手动WASD一次按键只发一次位移命令，停稳后显示实测位移和残差、返回键盘；不追赶0.1mm残差或自动倍增。
有效位移后检查0.3秒新鲜反馈稳定，未响应才等待1.5秒；普通无响应时确认保持并停稳后继续键盘操作。
移动期间按键不排队，Enter接受当前实测XY再试插。自动换点仍按0.1mm验收到位并检查发送前预算。
首次250→220mm记录240～220mm无接触运动参考，试插用运动参考初始化特征，避免静止转下降造成起步误报；人工重试复用原校准。
运输速度30%、放置视觉伺服20%，与主运行GUI默认值一致。
装管Enter后自动开始参考验证；每轮恢复到终点时当场Enter确认落座，再自动下一轮。
最后一轮的同一次确认直接松爪返回，无最后整批追认菜单；中途始终保持夹持。
每次装管内的试错、图像、六轴力矩和实际响应均保留；未当场确认的恢复不标为成功。
独立Z进展保护沿用3秒接近超时：连续无有效下降就停止保持、结束任务，不把运动异常直接标成受阻。
任务结束自动生成失败观测到本次成功位置的ΔX/ΔY样本；整次未成功则保留为未标注，不填零纠偏量。
每次试插导出220mm接受XY时的图像、受阻/终点图像、各自位姿与0.8秒力矩窗口；成功试插单独保存在`success.jsonl`。
训练片段按所需窗口检查有效性，等待或返回阶段的无效反馈不再导致此前完整数据一并被排除。
不再需要动作用途切换或逐段正确性标注，训练按完整装管任务分组。

```bash
cd /home/danny/TubesPickAndPlace/V4
../scripts/python.sh V4 scripts/insertion_teaching.py F6 --check-only
../scripts/python.sh V4 scripts/insertion_teaching.py F6 --rounds 5 --execute
```

采集10次正常和10次受阻六关节力矩，可用独立人工标注模式；两组均用EAIK连续MoveJ、最大2mm/s、控制器限速3%，XY均在220mm。
当前下降协议为v2：0.5秒短起步后匀速，发送周期扣除IO耗时，3秒无进展从首条实际指令计时。
自动接近校准无需按Enter；进入该阶段前清理积压按键，Enter/q仍可停止。旧v1阈值不可混用。
报警仅记录，由操作者在实际受阻时Enter停止、确认类别后才计入10次。无进展、反馈等保护保留。
一次装管先采正常10次，再在220mm用WASD调偏XY采受阻10次，中间保持夹持；两组采满才回观察位取管。

```bash
cd /home/danny/TubesPickAndPlace/V4
../scripts/python.sh V4 scripts/insertion_teaching.py F6 --torque-condition both --trials 10 --execute
```

`--trials 10`为每类10次，共20次；只测一类时将`both`换成`normal`或`blocked`。
结果保存在`output/insertion_torque/both/时间戳/`；`confirmed_trials.json`按类别列出确认次数、类内编号及CSV路径。
异常时另存`feedback_diagnostics.json`，记录反馈源年龄、SDK异常、线程和CAN错误计数，保留250ms反馈保护。
新MoveJ数据采集后，用`../scripts/python.sh V4 scripts/calibrate_insertion_obstruction.py /绝对路径/采集目录`
离线生成阈值候选及正常/受阻回放结果；拒绝混用旧MoveL及不同控制参数的数据，不自动改动默认阈值。
详细操作和六轴列名见[插入力矩采集说明](docs/insertion_teaching.md)。

新增独立[调整测试](docs/adjustment_test.md)：手动微调确认XY后自动下降实时检测。
初次到201mm且有效检测未触发时松爪；触发时中止下降、确认保持和静止后抬升，
顺序执行中心及X±1mm、Y±1mm五点一轮探索，每次高位XY修正后、每点下降前按Enter确认。
探索全程保持夹持，每点触发或到目标后回高位，一轮结束保持并输出对比，不自动选点放置。

```bash
cd /home/danny/TubesPickAndPlace/V4
../scripts/python.sh V4 scripts/adjustment_test.py --check-only
../scripts/python.sh V4 scripts/adjustment_test.py --execute --show
```

结果保存到`output/torque_test/adjustment_test/时间戳/`。检测仍可能漏检，未触发不表示确认无遮挡；
旧采集入口行为见下文，新入口的停止、松爪及探索边界见完整说明。

`scripts/torque_test.py`启动后自动回观察位1，张爪装管；闭爪后选择本次采集是否每轮微调XY。
默认中间孔位为2号架F6，基座XY=370.875、-84.418mm，目标高度为：高位250mm、微调210mm、下降终点201mm。
选择微调时，每轮在210mm用WASD/方向键调整XY、+/-改变步长、Enter确认；回250mm后Enter开始记录，
下降到201mm自动关闭记录并回210mm继续微调。
选择不微调时，到201mm自动停止记录，然后回250mm等待下一轮，整个采集中不再微调。

```bash
../scripts/python.sh V4 scripts/torque_test.py --execute --obstruction no --show
# 有阻挡实验将no改为yes
```

无阻挡与有阻挡分别保存到`output/torque_test/without_obstruction/`和`with_obstruction/`，
每次启动有独立时间戳目录，其中各轮为`round_001/`、`round_002/`。回升与微调不写入实验CSV。
完整操作、停止方式和夹爪诊断见 [docs/torque_test.md](docs/torque_test.md)。

XY十字探索：微调一次中心（初始步长0.5mm），依次定位中心、X±0.5mm、Y±0.5mm五点。
每点在250mm高位读取实际法兰反馈，XY误差≤0.1mm后等待Enter，确认后记录基线并下降到201mm，
关闭记录后原地回升至250mm，再进入下一点；结束保持最后一点高位。

```bash
cd /home/danny/TubesPickAndPlace/V4
../scripts/python.sh V4 scripts/torque_test.py --execute --xy-cross --show
```

结果保存到`output/torque_test/xy_cross_comparison/时间戳/`，下含`center/`、`x_plus/`、
`x_minus/`、`y_plus/`、`y_minus/`五组数据。未到位时继续发修正命令；连续两次无响应增大补偿，
有响应后恢复原目标修正。单次修正限1mm，超时或达到上限仍无响应时停止，不进入采集。
等待Enter后若位置漂移则重新定位并再次确认。0.5mm为指令间距，实际反馈偏移另存供对照；
提前停止或故障后不继续下一点。完整边界见[采集说明](docs/torque_test.md)，该模式仍无自动接触停止功能。

独立在线遮挡测试入口（复用相同装管/微调流程，仅提示和标记、不依据检测停止下降）：

```bash
cd /home/danny/TubesPickAndPlace/V4
../scripts/python.sh V4 scripts/obstruction_test.py --execute --show
```

仅用本轮高位下降数据估计两项J3特征的阈值，任一特征连续超限80ms记录“疑似遮挡”；输出至`output/obstruction_test/`。未触发不代表确认无遮挡。详见[遮挡测试说明](docs/obstruction_test.md)。
