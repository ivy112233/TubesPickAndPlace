# 中央 ID 4 独立抓取

[操作指南](../START_HERE.md) · 本页命令从 `projects/tube_sorting/` 执行。标定数据、实验报告和部分诊断工具仅在本机保存，路径相对于该目录。

入口为 [run_central_grasp.py](../scripts/run_central_grasp.py)，读取 [central_grasp.yaml](../config/central_grasp.yaml) 和 [中央码几何](../data/geometry/central_aruco/rack_geometry_m.json)。只操作盒 1。每个阶段都会从当前姿态直接 MoveJ 到保存的观察位 2，包括示教和仅对准。先确认起点、路径和新立板净空。每次运行前保持空爪，抓取持管结束后先处理实物再启动下一次。

## 几何和高度

两个 STEP 的长度单位为 mm，竖直方向是模型 Y。以各自安装底面为基准，130.2 × 130.2 mm 盒槽的承托面变化如下。

| 模型 | 底面 Y | 承托面 Y | 承托面距底面 |
|---|---:|---:|---:|
| [老版](../场景修改/老版基座.STEP) | −10（面 #588） | 30（面 #915） | 40 mm |
| [新版](../场景修改/放置Aruco码的基座.STEP) | −10（面 #1394） | 60（面 #729） | 70 mm |

承托面抬高 30 mm。中央码黑框 22.5 mm，码面和管口在架体系 Z=0，分格板在 −15 mm。中央码与左侧旧码都为 ID 4。程序只接受框选区域内一个完整的 ID 4。框选区域错误时仍可能选到左码，请核对投影。

机械臂安装面垫高 13 mm，试管架、夹爪和腕部相机安装关系不变。中央码流程的绝对法兰高度由 [central_heights.py](../common/workflow/central_heights.py) 统一换算。抓取伺服比单纯扣减 13 mm 的高度再提高 3 mm。H8 闭爪仍为 220 mm，名义下降 20 mm，实际下降距离按伺服结束时的法兰反馈计算。相机标定、力、开度和工具偏置保持原值。

| 法兰 Z（mm） | 改装前 | 改装后 |
|---|---:|---:|
| 全局观察位 3 | 533.781 | 520.781 |
| 抓取观察位 2 | 433.138 | 420.138 |
| 抓取接近高位 | 280 | 270 |
| 抓取视觉伺服 | 250 | 240 |
| H8 闭爪 | 233 | 220 |
| H8 单独抓取抬升后 | 283 | 270 |
| 持管转运下限 / 指令 | 290 / 292 | 277 / 279 |
| D9 近景对准与下降终点 | 270 | 257 |

中央码入口对内置观察位重新求逆解。自定义观察文件和显式传入的绝对 Z 按当前基座坐标直接使用。复用历史示教时只沿用相同相对高度、姿态、开度等条件下的图像特征。机械臂重新观察并定位，不会把旧的关节值或旧悬停记录当作新动作的起点。若底座还发生了倾斜或平移，请重新核对视野和示教参考。独立的双码、扫码和插管采集流程没有按本次垫高重新标定。

## 双臂 CAN 口核对

从单管分拣目录运行以下只读命令，检查当前接口、USB 位置、适配器序列号、状态和波特率。此命令不连接机械臂。

```bash
../../scripts/python.sh V4 -m tube_sorting.common.hardware.can_binding
```

| 用途 | USB 转 CAN 适配器序列号 | 2026-12-14 接口 | USB 位置 |
|---|---|---|---|
| 试管臂 tube_sorting | `002100445547570420303135` | can1 | 3-7.2 |
| 搬盒臂 box_transfer | `002B002F4648571020303731` | can0 | 3-7.1 |

上表按接入历史和项目运行记录推断。序列号识别适配器，无法识别另一端的机械臂。首次使用、换线后都要沿 CAN 线核对实物。接口编号可能随插拔或重启改变。搬盒项目有独立的接口配置，本项目的绑定不会改变它。

试管项目的实机驱动按 [can_adapters.yaml](../config/can_adapters.yaml) 的 `tube_sorting` 序列号选口。匹配数量不为 1、接口未启用、状态异常或速率不是 1 Mbit/s 时中止。连接前后会复核接口。标定和观察记录保留原始的 `arm.channel: can0`，新观察报告的 `settings.can_transport` 记录实际接口。若只需启用试管臂接口，确认对应序列号及接线后，再使用该接口名设置速率并启用。不要运行把第一个设备重命名为 can0 的单臂脚本。

## 底座沿 +X 前移 75 mm 后的观察测试

在原垫高 13 mm 的基础上，底座向固定试管架靠近 75 mm，安装朝向不变。以下命令须显式传入 `--base-forward-75mm`。旧观察位、手眼标定和抓放流程的默认值不变。前移后的观察位 2 记录只能与同样启用前移参数的悬停或完整流程配套使用。

| 观察位 | 相对原观察位的 X 变化 | 目标法兰 XYZ（mm） | 检查内容 |
|---|---:|---|---|
| 3 | −50 mm | 180.824，11.386，520.781 | 两盒中央码、投影和占用 |
| 2 | −65 mm | 75.433，68.600，420.138 | 盒 1 中央码、架体精定位和 H8 投影 |

逆解按路径分段计算以保持关节分支，实机从当前关节位置直接 MoveJ 到各自的终点。两条命令都将使能和移动机械臂。先核对试管臂的适配器序列号和接线、绑定的腕部 D435（801212071416）、空爪、实际路径净空和急停，退出其他相机或机械臂控制程序。第一步会闭合空爪。仅在确认图像、到位反馈和下一段路径无误后再执行第二步。

在单管分拣目录测试全局观察位 3，检查新输出目录中的 `occupancy_overlay.png`、`observation_arrival.json` 和 `run_report.json`。

```bash
../../scripts/python.sh V4 scripts/run_slot_approach.py --execute --observe-only \
  --base-forward-75mm --observation-position 3 --center-marker-roi 280 180 120 120 \
  --check-occupancy
```

再测试抓取观察位 2，检查 `source/refinement.json` 和 `projection/boxes_tube_top_z0mm_overlay.png`。H8 仅指定投影目标，不接近或抓取。

```bash
../../scripts/python.sh V4 scripts/run_central_grasp.py H8 --execute --observe-only \
  --base-forward-75mm --refine-rack
```

离线回归命令从 `projects/tube_sorting` 运行，使用模拟设备。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short -rs test/test_center_marker_projection.py test/test_central_grasp.py test/test_slot_approach.py test/test_rack_refinement.py
```

## 在单管分拣目录运行

每一条带 `--execute` 的命令都会启动实机。以下以盒 1 中有管的 F6 为例。先检查旧观察位 2 是否适用。如果需重教，手动到新观察位并停稳，用下列只读命令另存一份，再在观察命令中增加 `--observation-2 data/central_obs2_01.json`。观察记录不能覆盖。

```bash
../../scripts/python.sh V4 scripts/run_observation2_cycle.py --save-observation-2 \
  --observation-2 data/central_obs2_01.json
```

1. 抓取观察位 2 默认使用 `central_grasp.yaml` 中的 `470 25 90 85`（X、Y、宽、高，腕部原图像素）。仅观察时可加 `--select-roi` 手动框选两盒之间的中央黑框并按 Enter。每次观察使用新目录。

```bash
obs="output/visual_servo/central_grasp/obs_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_central_grasp.py F6 --execute --observe-only --output "$obs"
```

检查 `$obs/source/observation_projection/overlay.png` 中选定的码和目标，核对 `$obs/projection/boxes_tube_top_z0mm_overlay.png` 中可见槽位的点是否对应实际管口。独立抓取与持管转运均忽略 `--observation-run` 中保存的旧 ROI，每次重新拍照。可同时传入 `--center-marker-roi X Y W H` 覆盖本次抓取区域。全局观察位 3 的区域独立设置。

独立抓取入口可在上面的观察命令中增加 `--refine-rack`。程序先用中央 ID 4 定位，再用当前图中的管口和分格板交点求解架体位姿。盒 1 缺少分布式特征或精定位未通过时，停止在观察阶段。检查 `source/refinement.json`、`source/central_id4_pnp.json` 和成功后生成的 `source/central_visual_pose.json`。后续 `--observation-run` 会沿用该模式，重新采图求解，精定位结果会参与目标基座坐标计算。未启用时保留原单码行为。全局观察位 3 的回放目录不能用作抓取观察位 2 的 `--observation-run`。投影改善不能代替实测闭爪高度。

2. 在 240 mm 高度、10 mm 开度下示教。先点击示教窗口的实时画面获取键盘焦点。D/A 调整基座 ±X，W/S 调整 ±Y，也可以点击画面上方的方向按钮。每次只发送一个目标。等按钮恢复可用，再根据实测 ΔX、ΔY 决定下一步。等待期间的按键不排队。

默认步长 0.5 mm。若停稳反馈显示 XY 未产生可测位移，再按同一方向才会补偿上一次未走的距离。连续完全无位移时依次请求 0.5、1.0、1.5 mm，达到上限后暂停该方向的重复指令。补偿上限取抓取配置中的 `final_maximum_step_m` 和 `maximum_step_m` 较小值。手动设置的步长超过该值时只用所选步长，不再额外增加。检测到响应、换轴、反向、应用步长或冻结会清除旧补偿。若仍无位移，退出并检查本次目录的 `xy_steps.json`，请勿连续加大步长。

对准并停稳后按空格冻结采图，点选目标管口中心，核实对准后勾选确认，Enter 保存，Q 退出。冻结时 XY 锁定，按 R 恢复取景并清除选点。新记录指针为 `data/calibration/image_servo/central_grasp_parallax_z240mm_latest.json`。旧抓取记录保留。240 mm 必须重新示教，保存成功后才可执行自动对准、单独抓取或持管转运。D9 放置示教不受影响。

```bash
../../scripts/python.sh V4 scripts/run_central_grasp.py F6 --execute --teach --observation-run "$obs"
```

3. 仅对准。LK 跟踪接近后，在 30 mm 和 10 mm 开度下分别对准。结束时保持，不执行抓取下降。

中央码流程在观察位 2 的管口间距约为 20 像素。为减少密集管口之间的误匹配，初始跟踪和周期检测后的历史帧回放均使用 LK 金字塔最高层 2。可在新运行的 `lk_protocol.json` 中核对 `max_level`。往返误差上限仍为 1.5 像素，保留点少于 4 个时停止。若出现 `LK retained`，检查 `lk_capture/events.jsonl` 的 `lk_failure` 及对应帧。再次启动前确认空爪和从当前位置回观察位 2 的路径净空。

```bash
../../scripts/python.sh V4 scripts/run_central_grasp.py F6 --execute --align-only --observation-run "$obs"
```

中央码 XY 伺服在 30 mm 和 10 mm 开度下分别要求连续两张新的静止图像，管口中心与示教点的二维距离均须 ≤ 2 px。任何超限帧都会清零连续计数。第一帧合格后，下一帧若略微超限且比例项仍不足最小步长，先复测一次。同一条指令后最多这样复测一次。持续超限仍需纠偏。

每个开度独立使用本阶段的实测法兰 XY 和像素误差变化估计每像素对应的位移。只有前一步已有响应、累计像素变化达到 6 px 且未越过目标时，才允许在近目标区按实测比例调整步长。与无响应补偿不叠加，步长最多为原来的 1.8 倍且不超过 1.2 mm。未检测到位移且新目标与上一目标相差小于 0.1 mm 时，继续检查原指令的反馈。连续 4 次未达响应阈值则停止。

查看 `servo_report.json` 中的 `history`。`measured_m_per_px` 表示采用的实测比例，`recheck_boundary` 表示边界复测，`wait_stalled_goal` 表示等待原指令反馈。后两项不发送运动指令。终端单独统计每条命令首次反馈未达响应阈值的次数。

4. 核实闭爪法兰绝对 Z 后进行单管抓取。以下命令交互读取毫米数。也可把确认后的值换算成米填入 `central_grasp.yaml` 的 `grip_flange_z_m`，然后省略 `--grip-z-mm`。此命令会重新观察和对准。

```bash
read -rp '已核实的闭爪法兰绝对 Z（mm）: ' grip_z_mm
../../scripts/python.sh V4 scripts/run_central_grasp.py F6 --execute --grasp-only \
  --observation-run "$obs" --grip-z-mm "$grip_z_mm"
```

程序根据实际对准法兰 Z 计算下降量。默认以 5.1 mm 初始开度和 0.3 N 力指令闭合，按力反馈动态调宽，最小指令 4.5 mm，垂直抬升 50 mm 后保持。不会返回全局观察位、扫码、入库、放置、按压或自动松爪。运行结果保存在 `output/runs/central_grasp/`。动作完成不代表试管已被可靠夹持。

单管 `--grasp-only` 默认或显式 `--grip-force-n 0.3` 使用[抓管力控](central_auto.md#抓管力控)。反馈复核失败时停止，抬升后的最后指令保留。显式选择 `1.0` 或 `1.5` 使用旧定宽诊断，张爪和对准仍使用原配置。实际采用的闭爪指令记录在 `pick_plan.json` 的 `grip_force_n` 和 `run_report.json` 的 `settings.grip_force_n`。力指令与测得的力反馈分别记录。比较 H8 的两档力时保持 `--grip-z-mm 220`，使用不同的输出目录。

## 单管抓取诊断

仅中央码 `--grasp-only` 可用 `--grip-width-mm` 指定闭爪目标开度，可选 5.1、5.3、5.5、5.8 或 6.0 mm。力控模式下该值为初始开度，默认 5.1 mm，最后指令见 `grip_control.last_command_m`。旧定宽诊断不指定开度时仍为 6 mm。该参数不改变对准开度。抓取计划的 `grip_width_m`、运行报告的 `settings.grasp.grip_width_m` 和反馈判定的 `command_width_m` 均以米记录本次目标值。

以下旧定宽诊断示例使用垫高后 H8 的 220 mm 闭爪高度和 1.5 N 力指令，仅将目标开度从 6 mm 调到 5.5 mm。执行前请核对起点、空爪、H8 占用和路径净空，首次用空试管检查是否变形。

```bash
../../scripts/python.sh V4 scripts/run_central_grasp.py H8 --execute --teach --refine-rack
```

示教报告显示 `status=completed` 且 `profiles` 非空后，核对空爪返回观察位 2 的路径，再单独运行抓取。

```bash
out="output/visual_servo/central_grasp/H8_Z220_W5p5_F1p5_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_central_grasp.py H8 \
  --execute --grasp-only --refine-rack \
  --grip-z-mm 220 --grip-width-mm 5.5 --grip-force-n 1.5 --output "$out"
```

| 本次输出目录内文件 | 用途 |
|---|---|
| `pick_evidence/after_descent.png` | 下降到位、尚未闭爪，检查两指相对管口的位置 |
| `pick_evidence/after_close.png` | 闭爪停稳后、抬升前检查接触位置 |
| `pick_evidence/after_lift.png` | 抬升并保持后检查试管是否仍在指间 |
| 上述三张原图同名的 `.json` | 图像帧号、采集时间、邻近反馈、验证位姿及法兰 XYZ 与目标的偏差（mm） |
| `pick_evidence/feedback.jsonl` | 下降及抬升的 MoveL 轮询数据和三个停点的样本。包含阶段、时间、法兰位姿、开度（m）、有符号的力反馈（N）及新鲜度 |
| `pick_evidence/assessment.json` | 开度和力反馈统计、抬升信号范围、推断依据与结论 |

终端和 `run_report.json` 的 `status` 表示执行状态，`grasp_executed` 表示已执行闭爪动作。另看 `physical_outcome`。下表只适用于动作已完成的中央码单管测试。

| 反馈推断 | 含义 | 退出码 |
|---|---|---|
| `likely_held` | 闭爪及抬升后均有接触迹象，仍需核对实物 | 0 |
| `likely_empty` | 闭爪后和抬升后均缺少接触迹象，疑似空夹 | 3 |
| `possible_slip` | 闭爪后有接触迹象，抬升后消失，疑似滑脱 | 3 |
| `inconclusive` | 样本不足、不稳定或信号矛盾 | 3 |

仅独立抓取测试（`--grasp-only`）按以下规则推断夹持状态。闭爪后和抬升后各连续采 5 次，间隔约 50 ms。每次均须为新鲜有效反馈，且夹持力绝对值 ≥ 0.100 N。任一次低于阈值、无效或重复均不通过。两次停点都通过才能确认夹持。可检查报告中的 `passing_samples` 和 `min_abs_force_n`。开度、力反馈中位数和极差仅供停点诊断。

独立抓取测试保留闭爪前的 7 次基线采样和抬升过程的滑脱诊断。反馈判定仍需现场核对实物和净空。退出码 3 不会触发重夹、重复执行或松爪。执行失败时检查 `error` 和已写入的部分记录，先确认现场状态再操作。

## 盒 2 空爪放置检查

清空夹爪并确认运动路径后，从单管分拣目录执行。程序关闭空爪，到全局观察位 3 重新采图，默认中央码区域为 `280 180 120 120`。盒 2 必须有精定位支持，目标槽必须判空且无需复核。程序用同一帧的实际法兰反馈、手眼标定和架体位姿求分格板中心，再以 10% 速度 MoveJ 到槽上方，法兰 Z 为 257 mm。到位后张爪至 40 mm，预测目标位置并检测下边界，结束时保持原位。此高度仅用于空爪观察。不会按旧版 193 mm 参考伺服、插管、释放试管或按压。运动学检查不覆盖沿途碰撞。

```bash
out="output/visual_servo/central_placement/D8_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_slot_approach.py --execute --central-placement --slot D8 --output "$out"
```

到位后自动进行近景精定位。程序根据本次全局占用表匹配近景管口，用分格板交点和管口的不同高度重新估计相机与盒 2 的相对位姿，再将修正后的中心和位姿交给原下边界检测器。此次修正只影响近景图像分析。目标槽未被特征包围、排列无法唯一识别或定位失败时停止，不使用原投影继续检测。

| 文件 | 核对内容 |
|---|---|
| `target_view/projection/target_overlay.png` | 全局位姿传递的原预测，保留作对照 |
| `target_view/refined/projection/target_overlay.png` | 绿色十字为修正中心，橙色叉为原预测，青色标注为匹配管口，紫色圆点为分格板交点 |
| `target_view/refined/refinement.json` | 特征对应、修正前后误差、近景位姿和来源 |
| `target_view/boundary/overlay.png` | 原下边界算法的结果，需检查是否落在目标槽下边 |
| `run_report.json` | `close_refinement`、`target_boundary` 及出错阶段。候选结果不代表已完成放置对准 |

## 中央码空爪放置示教与自动对准

从单管分拣目录在同一 Bash 终端依次执行。两次都需要夹爪为空，盒 2 D9 为空槽，运动路径无干涉。程序先闭合空爪到全局观察位 3，再以 10% 速度接近 D9 并张爪到 40 mm。近景示教及伺服保持目标法兰高度 257 mm 和竖直姿态。两种模式都不执行插管、松管、按压或自动回程。原 `--central-placement` 无附加选项时仍只做空爪检查。

### 示教 D9

```bash
teach="output/visual_servo/central_placement/D9_teach_$(date +%Y%m%d_%H%M%S)"

../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --execute --central-placement --slot D9 \
  --teach --step-mm 0.5 \
  --output "$teach"
```

点击实时画面获得键盘焦点。W/S 沿基座 Y 正向/负向，A/D 沿基座 X 负向/正向。也可点击方向按钮。默认每步 0.5 mm，速度 3%，等待实测反馈后再按。编辑步长后点「应用步长」。微动无响应时再次按同向可补偿未完成位移，默认步长下单次补偿后的总指令不超过 1 mm，不自动重发。按空格冻结静止配对帧，程序对该帧重新精定位，标出下边界黄线和中点绿十字。按 R 返回实时画面。仅在实际夹持轴对准 D9、黄线确实沿该槽下边界时勾选确认，按 Enter 保存并退出。Q 或 Esc 取消。保存后保留完整示教目录，包含下边界原始证据和 `placement_reference.json`。此记录不覆盖旧版放置标定。

### 用空试管辅助判断 D9 对准

空爪启动，D9 保持空槽，准备可移除的试管支架。全程不从盒 1 取管。先确认在 257 mm 法兰高度有足够空间放入示教管，夹稳后管底能悬空并避开分格板和相邻管口。净空不够时停止，不能用试管撬动槽壁或架体。

```bash
teach="output/visual_servo/central_placement/D9_tube_teach_$(date +%Y%m%d_%H%M%S)"

../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --execute --central-placement --slot D9 \
  --teach --with-tube --step-mm 0.5 \
  --output "$teach"
```

1. 等空爪到达 D9 上方、张开 40 mm 并出现示教窗口。用支架托住竖直的空试管，尽量保持与实际抓取相同的夹持部位。手和支架离开夹指闭合范围，点击画面，按 G 并确认。目标开度 5.5 mm，力设定 1.5 N。
2. 目视确认夹稳后移开支架，确认管底悬空、微调路线无干涉，按 T 确认，使用 WASD 微调。开度异常或无法确认夹稳时，支托好试管按 O 放弃，不保存。
3. 管底对准后先用支架重新托好试管，避免推动机械臂或试管架。按 O 确认原位张爪，XY 随即锁定。取走试管及支架，确保 D9 仍为空槽，按空格检测下边界。R 仅恢复取景，不能再微调。核对黄线和绿色中点后勾选并按 Enter。退出或异常停止不会主动松爪。
4. `tube_alignment.json` 保存持管对准和张爪后的实测位姿、关节、开度及力反馈。与松爪前相比，位姿偏移超过 0.5 mm 或 0.01 rad 会停止保存。成功后生成的 `placement_reference.json` 仍为 257 mm、40 mm 空爪参考，使用下方同一自动空爪对准命令复测。

### 自动空爪对准 D9

```bash
align="output/visual_servo/central_placement/D9_align_$(date +%Y%m%d_%H%M%S)"

../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --execute --central-placement --slot D9 \
  --align-only --reference "$teach/placement_reference.json" \
  --output "$align"
```

若重新打开终端，先恢复 `teach` 为示教时打印的目录路径。启动时验证参考点、原始图像、反馈、手眼、几何和示教条件。每轮停稳后采集新图，执行近景精定位和相同阈值的下边界检测，用中点像素误差驱动 XY 微调。XY 伺服与抓取视觉伺服均按 20% 速度执行。连续 3 帧误差均不超过 1 px，帧间最大距离不超过 1 px，通过后保存 `aligned_pose.json` 并保持。记录 `servo/servo_report.json` 和各步 `servo_overlay.png`，绿色表示检测中点，红叉表示示教参考点。对准结果只适用于空爪验证。

### 空爪放置伺服提速与免交互回归（2026-12-14）

`config/slot_approach.yaml` 中的 `servo.central_geometric_first_step` 默认开启。只在中央码空爪自动对准的第一帧、超出近目标范围时尝试几何粗纠偏。利用本帧的相机内参、近景修正后的分格板平面、手眼标定和实测法兰位姿，求观测中点与示教中点射线在平面上的交点，换算成基座 XY 位移。按最大分量误差预留 6 px 给 PD，单步仍不超过 5 mm，目标与粗接近锚点的 XY 距离仍不超过 20 mm。几何估计无效或沿 PD 方向没有更多进展时使用原 PD。检测拒绝、图像过期或越过运动限制仍按原逻辑停止。将开关设为 `false` 可关闭几何首步。

在 `servo/servo_report.json` 中，首步 `action=geometry` 表示采用了几何粗纠偏，`geometric_xy_m` 是未限步的估计，`command_xy_delta_m` 是实际请求的步长。若跳过估计，可查看 `geometry_skipped`。后续用新图像及实际反馈执行 PD、响应检查与回退。无响应计数与放置对准采用同一欧氏误差判据，单帧达标不能清除无响应记录。仍要求连续 3 张不同的静止图像各自误差 ≤ 1 px 且最大两两距离 ≤ 1 px，确认期间不移动。持管转运、插入和人工确认逻辑不变。

下面两条命令均在单管分拣目录运行，全程离线，无需输入或图形界面。第一条是专项测试，第二条为扩展回归。

```bash
../../scripts/python.sh V4 -m pytest -q -s -p no:cacheprovider --tb=short -rs test/test_placement_speed.py </dev/null
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_placement_servo.py test/test_servo_response_wait.py test/test_slot_global_sides.py test/test_target_boundary.py test/test_slot_boundary.py test/test_slot_approach.py test/test_placement_demo.py test/test_hybrid_boundary.py test/test_center_marker_projection.py test/test_placement_speed.py test/test_placement_alignment_prefix.py test/test_eaik_servo.py test/test_grasp_pd_servo.py test/test_rack_refinement.py test/test_central_placement.py test/test_central_hover.py test/test_central_upright.py test/test_central_insert.py </dev/null
```

专项测试 18 项通过。固定模拟场景的运动指令从 6 条减少至 5 条。两个 H3 → D9 归档目录（`20261214_164526_818070_H3_D9`、`20261214_164748_433337_H3_D9`）共 50 帧。对相同的近景输入交替运行修改前后的检测代码，完整边界 JSON 内容相同。含图像和报告写盘的边界检测均值由 233.32 降至 153.61 ms/帧，侧边交点提取均值由 151.72 降至 74.77 ms/帧。耗时受机器负载与存储影响。新首步会改变轨迹，所以只用成功记录首帧验证新指令及采样逆解。未实测整段耗时或实体入槽精度。扩展回归 402 项通过，SSH 环境缺少 X 显示，跳过 2 项 Tk 示教窗口测试。测试目录被上层仓库忽略。

如需对当前前移 75 mm、垫高 13 mm 的安装做单独的 D9 空爪实机测试，以下命令会直接启动设备并移动机械臂，不弹窗、不等待按键，不抓取或插管。仅适用于示教条件和设备绑定一致、空爪、目标槽空置、运动范围已清空且现场可随时停机的情况。此命令未在本次离线验证中执行。

```bash
../../scripts/python.sh V4 scripts/run_slot_approach.py \
  --execute --central-placement --slot D9 --align-only --base-forward-75mm \
  --reference output/runs/central_placement/D9_tube_teach_20261213_200923/placement_reference.json
```

### 离线验证记录

2026-12-13 试管辅助示教回归 188 项通过，无跳过。D9 使用历史图像和模拟夹爪验证确认、四向微调、原位张爪、漂移拒绝、开度异常退出和空爪伺服。未连接实机，支架净空、实际夹持和管轴对准仍需现场确认。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_placement.py test/test_placement_teaching.py test/test_grasp_teaching.py test/test_assembly_teaching.py test/test_placement_servo.py test/test_rack_refinement.py test/test_slot_approach.py test/test_target_boundary.py
```

2026-12-13 相关测试 260 项通过，无跳过。D9 回放结果保存在 `output/tests/central_placement/D9_270_20261213_185838`。

D9 近景回放的下边界中点为 (341.205, 242.462) px，与原记录一致。该像素仅用于回放核对。使用 D9 记录、模拟设备和 Tk 窗口验证四方向单步、冻结确认、加入 4 px 横向偏移后的 XY 修正和连续三帧确认，并检查拒绝旧标定及篡改的参考点。未连接相机或机械臂。

```bash
out="experiments/tests/central_placement/D9_270_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D9 --replay-placement output/runs/central_placement/multi_20261213_184605/D9 --output "$out"
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_grasp_teaching.py test/test_placement_teaching.py test/test_assembly_teaching.py test/test_placement_servo.py test/test_servo_response_wait.py test/test_servo_preview_demo.py test/test_slot_approach.py test/test_rack_refinement.py test/test_target_boundary.py test/test_target_projection.py test/test_central_grasp.py test/test_central_placement.py test/test_eaik_servo.py
```

## 全局观察与空爪放置的中央码双解验证

全局观察和空爪放置均对同一帧的两个 IPPE 候选分别检查原始重投影误差、架体精定位和盒 2 的特征覆盖。没有候选通过时停止，只有一个通过时沿用该候选。两个候选都通过时，须满足相对姿态角差 ≤ 0.5°，两盒各槽的占用判断一致且无未知槽，再按以下范围检查位置差。

- 指定放置槽时检查盒 2 目标槽。自动取放还检查 `auto_source` 指定的盒 1 抓取槽。每个任务槽的槽面、管口位置差均须 ≤ 1 mm。全架 400 点最大差保留作诊断，其他槽的位置差不单独中止任务。
- 未指定目标的全局观察仍检查双盒全部 400 点，最大位置差须 ≤ 1 mm。

通过后选独立验证 RMS 较低的候选，验证误差缺失或相同时停止。普通单解和近景检测阈值保持不变。

未通过判定时保留诊断记录，停止投影，不更新占用。双解判定保存在 `ippe_resolution.json`，成功时也写入 `run_report.json` 的 `refinement.ippe_resolution`。两者均通过时，`agreement` 记录任务槽、占用参数、位姿差、占用分歧和拒绝原因。`source_delta_mm` 对应抓取管口，`target_delta_mm` 对应放置槽面，`source_max_delta_mm` 与 `target_max_delta_mm` 分别取该槽两平面的最大值。加载位姿时用原图和对应参数重算。候选间差异表示一致程度，不能用作实测定位精度。

2026-12-13 晚间两帧失败记录回放均选择候选 1，D9 均为空。H3 → D9 的目标差 0.026 mm，全架最大差 0.396 mm，相对角 0.102°。H8 → D9 的目标差 0.023 mm，全架最大差 0.356 mm，相对角 0.088°。每帧内部两解对所有槽位的占用判断一致。两次均通过全局定位和接近规划，原记录缺少到位图像，未执行近景伺服或实机运动。另回放 E8 全局记录和 D9 空爪检查记录，原 D9 中心与下边界中点复现。回归测试 185 项通过，0 项跳过。全局观察位 3 的模拟反馈已按垫高 13 mm 后的观察位更新，实机到位验证不变。

从单管分拣目录执行下列离线验证命令。回放证据见 H3 → D9（`output/reports/D9_ippe_replay_20261213_224223_073803049/20261213_223811_042453_H3_D9/ippe_resolution.json`） 和 H8 → D9（`output/reports/D9_ippe_replay_20261213_224223_073803049/20261213_223852_876970_H8_D9/ippe_resolution.json`）。

```bash
out="output/reports/D9_ippe_replay_$(date +%Y%m%d_%H%M%S_%N)"
echo "$out"
for run in 20261213_223811_042453_H3_D9 20261213_223852_876970_H8_D9; do
  ../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D9 \
    --replay-observation "output/runs/central_hover/$run/destination/observation" \
    --output "$out/$run" || exit 1
done
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot E8 --replay-observation output/runs/central_placement/multi_20261213_183718/E8/observation --output "$out/E8"
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D9 --replay-placement output/runs/central_placement/multi_20261213_184605/D9 --output "$out/D9"
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_rack_refinement.py test/test_center_marker_projection.py test/test_joint_rack_pose.py test/test_split_rack_pose.py test/test_slot_approach.py test/test_red_occupancy.py test/test_central_grasp.py test/test_central_placement.py test/test_central_hover.py test/test_central_upright.py test/test_central_insert.py
```

2026-12-13 使用 E8 失败帧，候选 1 精定位后中央码 RMS 为 0.743 px，候选 2 为 1.033 px，后者超过原有 1 px 上限。E8、D9、C3、C8 均在该全局帧判空并生成接近计划。E8 失败记录没有到位图像，四个目标的近景仍需实测。另用 D6 完整记录重放，目标法兰位姿、近景中心、下边界中点与原记录一致。离线测试 122 项通过，无跳过。未连接设备，未验证实际运动路径的碰撞间隙。

以下命令在单管分拣目录执行，回放结果位于 `output/tests/central_placement/ippe_20261213_184416`。

```bash
src="output/runs/central_placement/multi_20261213_183718"
out="experiments/tests/central_placement/ippe_$(date +%Y%m%d_%H%M%S)"
echo "$out"
for slot in E8 D9 C3 C8; do
  ../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot "$slot" --replay-observation "$src/E8/observation" --output "$out/$slot" || break
done
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D6 --replay-placement "$src/D6" --output "$out/D6"
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_rack_refinement.py test/test_center_marker_projection.py test/test_joint_rack_pose.py test/test_split_rack_pose.py test/test_slot_approach.py test/test_target_projection.py test/test_central_grasp.py test/test_coarse_projection.py
```

## 近景放置离线验证

在单管分拣目录运行。用 `--replay-placement` 传入完整的空爪实机检查目录，可同时回放全局和近景。它与 `--execute` 互斥，只生成新记录。原 `--replay-observation` 只检查全局定位和接近规划。

```bash
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D8 --replay-placement output/runs/central_placement/D8_20261213_181130 --output "output/tests/central_placement/D8_close_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_rack_refinement.py test/test_center_marker_projection.py test/test_coarse_projection.py test/test_target_projection.py test/test_slot_approach.py test/test_target_boundary.py test/test_slot_global_sides.py test/test_slot_boundary.py test/test_hybrid_boundary.py test/test_placement_alignment_prefix.py
```

2026-12-13 使用 D8 18:11:30 的原始记录，自动匹配 28 个管口、4 个分格板交点。近景匹配点 RMS 从 43.88 降至 3.68 px，目标槽面中心预测为 (338.23, 216.00) px，原阈值下得到下边界候选中点 (341.19, 245.60) px。原始投影重放仍因槽宽超限被拒绝。143 项离线测试通过，无跳过，未连接设备。放置伺服参考与持管松爪高度仍需现场核实。

## 离线复核

2026-12-13 空爪放置检查使用以下两组测试，分别通过 199 和 35 项，无跳过。回放 18:04 的观察位 3 记录，D8 生成接近计划，已占用的 F6 在生成计划前被拒绝。未连接硬件，回放不验证到位图像。以下命令在单管分拣目录执行。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_center_marker_projection.py test/test_coarse_projection.py test/test_target_projection.py test/test_slot_approach.py test/test_red_occupancy.py test/test_central_grasp.py test/test_observation2_cycle.py
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_rack_refinement.py test/test_joint_rack_pose.py test/test_split_rack_pose.py
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D8 --replay-observation output/runs/central_placement/obs_20261213_180435/observation --output "output/tests/central_placement/D8_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot F6 --replay-observation output/runs/central_placement/obs_20261213_180435/observation --output "output/tests/central_placement/F6_occupied_$(date +%Y%m%d_%H%M%S)"
```

以下为抓取测试记录。

2026-12-13 闭爪力参数测试共 208 项通过。增加独立闭爪开度后复测，212 项通过，两次均无跳过，未连接硬件。在 单管分拣目录执行以下命令。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_grasp.py test/test_central_pick_evidence.py test/test_grasp_only.py test/test_observation2_cycle.py
```

2026-12-13 单管抓取诊断回归共 209 项通过，无跳过。使用模拟设备测试了四种反馈结果，未连接机械臂或相机。在 单管分拣目录执行以下命令。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_pick_evidence.py test/test_central_grasp.py test/test_transport.py test/test_grasp_only.py test/test_observation2_cycle.py
```

在单管分拣目录执行下列测试，不连接相机或 CAN。

```bash
../../scripts/python.sh V4 -m pytest -q --tb=short -p no:cacheprovider \
  test/test_grasp_teaching.py test/test_grasp_from_alignment.py \
  test/test_grasp_observation_test.py test/test_source_reprojection.py \
  test/test_center_marker_projection.py test/test_grasp_approach.py \
  test/test_observation2_cycle.py test/test_central_grasp.py \
  test/test_grasp_only.py test/test_inner_rim.py
```

中央码用例使用合成双 ID 4 图像、已有观察位反馈、模拟设备和模拟口沿测量。旧独立抓取测试中的 2026-10-05 原图缺失时，改用项目随附的 `test/fixtures/v16_grasp/grasp_mouth/wide_initial.png` 及其人工参考中心。该回放不能验证现场新高度下的检测效果。

另以架体原点在机械臂基坐标系 (439, 179, 94) mm、偏航 180°、无倾斜作为估算，使用 280 mm 接近、250 mm 伺服、207 mm 闭爪、257 mm 抬升终点预检。F6、K1、K10 找到运动学解。A1、A10 在 280 mm 无合法解，A1 在 250 mm 也无合法解。以上是估计位置的结果，不代表当前实物可达性或碰撞检查。现场以重新定位、路径检查和实测为准。

## H8 抓取后持管悬停于 D9 上方（2026-12-13）

实机入口为 `scripts/run_central_hover.py`。初始空爪，盒 1 H8 放空试管，盒 2 D9 留空，撤走示教支架。先用现有空爪示教在 257 mm 对准 D9，复核本次全局占用，再执行 H8 新观测和 240 mm 视觉伺服。闭爪法兰 220 mm、初始开度 5.1 mm、目标力 0.3 N，开度根据反馈调节，最小指令 4.5 mm。持管转运的法兰 Z 下限为 277 mm。根据当前 2 mm 到位容差，抬升和转运终点指令设为 279 mm，即从闭爪位置竖直抬升 59 mm。独立抓取的抬升量未变。

默认保持竖直，不加 `--allow-tilt`。优先尝试直接到槽中心正上方。若无合法逆解，程序尝试在原倾斜方案的法兰 XY 保持竖直，并预检后续下降对中路径。若两条路径均失败则停止。人工确认前会提示偏移量。按上次 H8 和 D9 的 XY，279 mm 高位预备点距离 D9 中心约 7.88 mm。此时管底尚未对中，不能直接向下插管。旧的显式 `--allow-tilt` 仍会指令 4° 外倾。

```bash
out="output/visual_servo/central_hover/H8_D9_Z277_$(date +%Y%m%d_%H%M%S)"
../../scripts/python.sh V4 scripts/run_central_hover.py H8 D9 \
  --execute --hover-z-mm 277 \
  --observation-run output/runs/central_grasp/obs2_refined_20261213_163526 \
  --reference output/runs/central_placement/D9_tube_teach_20261213_200923/placement_reference.json \
  --output "$out"
```

程序在抓取下降前分段采样检查竖直抬升与转运的逆解和关节限位，抬升后按实测反馈复算。在 H8 上方暂停时，确认夹持稳定、管底完全出槽、转运过程中管底和夹具高于全程障碍、D9 仍为空，才输入 `D9` 并回车。无法确认时直接回车取消转运，程序请求保持当前位置，不发松爪指令。人工确认后记录夹爪反馈，复核位姿并再次检查路径，转运速度由 `config/central_grasp.yaml` 的 `loaded_transfer_speed_percent` 独立控制，当前为 20%。转运前、运动反馈回调及到位时检查法兰高度，实测低于 277 mm 或倾角超限时停止。离散采样和到位容差不能保证连续净空。持管阶段不执行 XY 视觉纠偏、扫码、插管或释放。悬停照片见 `pick/hover_view/current/wrist_original.png`，夹持反馈和各阶段照片见 `pick/pick_evidence/`。

### 提前完成 XY 对中，再竖直下降（2026-12-14）

优先在无邻管的条件下试验，使用空试管。先检查 `pick/run_report.json` 中的 `hover.hover_mode`。竖直预备位为 `vertical_staged`，直接到目标正上方为 `vertical_direct`。两种模式都预检两段 MoveL 的连续逆解，274 mm 不可达时停止。仅在仍处于该次悬停、试管和架体未移动时运行下面的独立下降命令。省略 `--execute` 可仅做离线预检。

```bash
../../scripts/python.sh V4 scripts/run_central_upright.py --hover-run "$out" --execute
```

1. 在约 279 mm 处，从侧面检查管底到分格板的垂直净空，确认两段路径均无干涉。输入槽号、空格及扣除测量误差后的实测净空毫米数。程序按当前法兰高度、姿态和到位容差计算所需净空，第一段另计盒 2 管口高出分格板的 15 mm。
2. 以 10% 速度下降至 274 mm，同时完成 XY 补偿。停稳后检查法兰位置、倾角和夹持点。法兰和夹持点各自的 X 误差须在 1 mm 内，Y 误差须在 1.5 mm 内。检查终端显示的估计间隙和现场实际情况。确认管底对准、未滑移、下方无干涉且人员退出后，输入 `D9 Z`。无法确认时直接回车，停止并保持夹持。
3. 程序再次核对停稳反馈，从实测关节与法兰位姿重新计算逆解。锁定实测法兰 XY 和偏航角，以 10% 速度竖直下降至 257 mm。运动中监测法兰横向漂移和夹持点相对目标的偏差。独立命令到此保持夹持，不插管、不松爪。

查看本次 `central_upright` 目录中的 `pick_evidence/at_xy_alignment.png`、`run_report.json` 的 `xy_alignment` 和 `vertical_drop_plan.json`。后者记录停稳复核后实际采用的第二段计划。净空估算假设试管沿工具轴且未滑动，不能证明无碰撞。

根据 12 月 13 日 22:44:57 的悬停反馈和目标夹持点坐标，用标称竖直姿态与 −90° 偏航角离线重算 D9 两段轨迹（`output/reports/D9_early_xy_20261214_151917_511991/review.json`）。两段最小采样关节余量分别约为 0.293° 和 0.810°，第二段 XY 指令变化为 0 mm。若沿用上次 25 mm 净空估算，274 mm 对中点的管底比邻管口高约 4.98 mm。该数值不能代替本次测量。未连接实机。

在 `projects/tube_sorting` 下运行以下离线回归命令，222 项通过，0 项跳过。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short -rs test/test_central_upright.py test/test_central_hover.py test/test_central_insert.py test/test_central_grasp.py test/test_central_placement.py test/test_transport.py test/test_observation2_cycle.py test/test_central_pick_evidence.py
```

### LK 启动延迟检查（2026-12-13）

使用共享 `LiveLKStream` 的流程在开始接近之前等待连续 3 帧 LK 跟踪结果，每帧从相机主机接收到发布的延迟均须不超过 50 ms。初始定位和重复轮询不计数，超限时重新计数。放行前再次核对最新帧延迟。原有启动超时、运动期间 250 ms 保护、4 个有效点下限和 1.5 px 往返误差上限均保留。新运行可查看 `lk_protocol.json` 中的 `startup_max_age_s`、`startup_required_frames`、`maximum_output_age_s` 以及 `lk_capture/events.jsonl` 中的 `lk_startup_ready` 事件。

H8 离线回放报告见 `output/reports/H8_LK_startup_20261213_203357/replay.json`。20 时 28 分的失败记录原先在第 333 帧进入接近阶段，延迟 233.15 ms。新条件下第 340、341 帧才连续满足要求。第 342 帧仅有原图，离线重算保留 8 个跟踪点。以该帧离线 LK 耗时代替缺失的实时处理延迟，估计第 342 帧可放行，较原来晚约 67 ms。18 时的成功记录按已记录时间回放，从第 298 帧推迟到第 306 帧，约增加 44 ms。两次回放都未连接机械臂或相机。

在单管分拣目录执行以下回归命令，164 项通过，0 项跳过。补充启动事件断言后复跑其中的 LK 模块，16 项通过，0 项跳过。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_periodic_lk_runtime.py test/test_periodic_lk_alignment_script.py test/test_central_hover.py test/test_central_grasp.py test/test_observation2_cycle.py
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_periodic_lk_runtime.py
```

### H8 独立抓取判据回放（2026-12-13）

`output/reports/H8_force_0p1N_20261213_204310/replay.json` 保存了 5 组历史记录的离线重判结果。20 时 35 分的 H8 悬停测试在闭爪后和抬升后均为 5/5，最小力反馈绝对值分别为 0.188 N 和 0.134 N。18 时的成功记录也通过，另 3 次未能提起的记录均在抬升后未通过。原始数据未改动，未连接机械臂或相机。

在单管分拣目录执行以下离线回归命令，159 项通过，0 项跳过。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_pick_evidence.py test/test_central_grasp.py test/test_central_hover.py test/test_observation2_cycle.py
```

### 持管悬停改为人工确认夹持（2026-12-13）

`run_central_hover.py` 继续记录闭爪后、抬升后、转运前和到达后的图像与原始夹爪反馈。闭爪和抬升期间根据力反馈调宽，转运前重新核对开度和夹持力，转运开始后不再调宽。操作者必须检查实物夹持和路径净空后再输入目标槽号。抬升后核对法兰上升记录和到位状态，转运时仍检查高度、倾角、通信状态、反馈新鲜度和设备故障。报告的 `physical_outcome: unverified` 表示没有自动判定夹持结果，转运完成以 `phase: hover_complete_hold` 为准，`hover.operator_confirmed_before_transfer` 只说明转运前已由操作者确认。

使用 `H8_D9_Z290_20261213_205654` 的原始反馈离线回放，模拟人工确认并在转运命令处截停。横移前末次力反馈绝对值为 0.080 N，程序进入 `loaded_transfer_to_hover`。没有连接相机、机械臂或执行转运。

在单管分拣目录执行以下离线回归命令，164 项通过，0 项跳过。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_pick_evidence.py test/test_central_grasp.py test/test_central_hover.py test/test_observation2_cycle.py
```

### H8 抬升与转运回放（2026-12-13）

使用 `H8_D9_Z290_20261213_210139` 的 65 条抬升和 63 条转运反馈，模拟人工确认，离线执行至记录末尾。最后一次开度 5.67 mm、力反馈 −0.084 N 不再触发停止。没有采集到此后的实机轨迹。本次未连接机械臂或相机。重跑完整命令前应恢复空爪起始状态，确认盒 1 H8 有测试管、盒 2 D9 为空，且从当前位姿返回观察位的路径无干涉。持管停在转运途中时不要直接重跑。

从单管分拣目录执行以下命令。相关回归 166 项通过，0 项跳过。将测试基线同步为本次实测的 0.037 N 后复跑悬停模块，19 项通过，0 项跳过。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_pick_evidence.py test/test_central_grasp.py test/test_central_hover.py test/test_observation2_cycle.py
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_hover.py
```

### 改装前历史记录（270 mm，不能续跑）

以下为基座垫高前的回正试验。新版本通过运行报告核对基座和悬停模式，不接受这些记录作为起点。

本次 H8 到 D9 的法兰 Z 为 292.404 mm，倾角 4.007°。按法兰沿工具轴 113 mm 计算，夹持点相对空爪对准位置的 XY 距离为 0.376 mm。工具轴上更远的管底还会受倾角影响。按实测起点规划一次速度 10% 的 MoveL，法兰平移约 (+7.68, −2.94, −22.40) mm，同时回正。以原先的空爪对准结果确定终点 XY，监控途中姿态、高度和夹持点偏差。近景投影仅用于事后复核。

净空指当前试管最低点到白色分格板上表面的垂直距离。在试管沿夹爪轴线且分格板高于基座零平面的前提下，以法兰下降量、回正引起的额外下降上界和位置容差估算所需净空。该记录约为 25.12 mm，以实时计算为准。扣除测量误差后必须仍大于程序要求，并另行确认管底和夹爪的整个运动范围避开邻管、支架和分格板。人员和量具退出运动范围后，输入槽号、空格、净空毫米数。无法确认就直接回车取消。到位后保持夹持，检查 run_report.json、pick_evidence/at_upright.png 和 upright_view 下的近景结果。程序不根据力值判断夹持稳定性。

以下是当时的预检结果。历史记录离线预检通过，最小采样关节余量 1.61°。相关回归 54 项通过，0 项跳过。未连接实机，未验证真实管底净空或碰撞。

```bash
../../scripts/python.sh V4 scripts/run_central_upright.py --hover-run output/runs/central_hover/H8_D9_Z290_20261213_210807
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_upright.py test/test_central_hover.py test/test_central_pick_evidence.py test/test_transport.py
```

### 垫高 13 mm 后的离线验证（2026-12-13）

以 `H8_D9_Z290_20261213_210807` 的实测 XY 和姿态为输入，重新计算观察目标和近景目标。原抓取示教、D9 空爪下边界参考和手眼标定均通过读取检查。位姿数据见 离线预检报告（`output/reports/base13_H8_D9_20261213_213651/report.json`）。D9 正上方竖直法兰 Z=277 mm 时关节余量约 0.10°，278、279 mm 无合法逆解。选取竖直预备位后，抬升 30 点、转运 105 点、下降对中 12 点均有连续逆解，最小采样关节余量约 0.61°。本次没有连接实机或验证物理碰撞。

在单管分拣目录执行以下命令，210 项测试通过，0 项跳过。改装前 D9 历史图像按原坐标回放成功。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_grasp.py test/test_central_hover.py test/test_central_placement.py test/test_central_upright.py test/test_central_pick_evidence.py test/test_observation2_cycle.py test/test_transport.py test/test_rack_refinement.py
../../scripts/python.sh V4 scripts/run_slot_approach.py --central-placement --slot D9 --replay-placement output/runs/central_placement/multi_20261213_184605/D9
```

### 观察位 2 默认区域和放置伺服速度（2026-12-13）

抓取观察位 2 的默认区域为 `470 25 90 85`，全局观察位 3 仍为 `280 180 120 120`。中央码自动放置对准读取 `config/slot_approach.yaml` 的 `servo.speed_percent`，当前与 `config/grasp_only.yaml` 的 `grasp.speed_percent` 一致，均为 20%。全局观察位和空爪粗接近仍为 10%，视觉采样时长、误差阈值、下降和转运速度均未改变。

使用原始观察目录 `obs2_refined_20261213_163526` 和 H8 抓取失败图 `H8_D9_base13_20261213_215753` 做离线复核（`output/reports/obs2_roi_speed_20261213_220208/summary.json`）。新区域排除了左侧旧码，中央 ID 4 的重投影 RMS 为 0.062 px，试管架精定位匹配了 113 个管口。该帧仍未通过后续的 5 mm 净空检查。没有连接机械臂或相机。

从单管分拣目录运行以下命令，103 项测试通过，0 项跳过。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_grasp.py test/test_central_hover.py test/test_central_placement.py test/test_placement_servo.py test/test_rack_refinement.py
```

## 240 mm 抓取伺服离线验证

用 `H8_D9_base13_20261213_220812/pick` 的原始观察帧和配对法兰反馈回放。示教与单独抓取都以 270 mm 接近，240 mm 伺服。估计管口净空从 4.41 mm 提高到 7.41 mm，通过原有大于 5 mm 的检查。按粗定位 XY 预检，220 mm 闭爪和 270 mm 抬升有连续逆解。闭爪时工具中心点估计高出分格板 2.41 mm，需现场核对实际间隙。离线报告（`output/reports/H8_Z240_20261213_221518/report.json`） 未使用实机，未验证碰撞或实际夹持效果。

从单管分拣目录执行以下回归测试，321 项通过，0 项跳过。包括新高度示教读写、拒绝 237 mm 和 250 mm 旧记录、独立抓取下降与抬升。

```bash
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_grasp.py test/test_central_hover.py test/test_grasp_teaching.py test/test_grasp_approach.py test/test_grasp_pd_servo.py test/test_central_placement.py test/test_grasp_only.py test/test_observation2_cycle.py
```

## 中央码持管分步插入

入口为 [run_central_insert.py](../scripts/run_central_insert.py)。两种启动方式互斥。插管段不重新抓取、不回观察位装管、不加入 XY 偏移、不扫码、不按压。程序用本次空爪对中位置核对夹持轴，腕部相机仅用于记录和复核，无法直接测得管底是否入槽。首次请用空试管。现场需能从侧面观察试管与分格板，并能停机。无自动触底或接触力卡阻检测。

### 从本次已对中持管位继续

只有仍保持同一支试管、夹爪和架体未移动、该次记录为 `upright_complete_hold` 时使用。将 `upright` 设为本次 `central_upright` 输出目录。257 mm 持管近景必须成功复核盒 2 的目标槽，否则停止插管。该复核无法判断管底是否对准，仍需从侧面确认。省略 `--execute` 只做离线预检。

```bash
../../scripts/python.sh V4 scripts/run_central_insert.py \
  --upright-run "${upright:?请先指定本次对中输出目录}" \
  --execute
```

### 从空爪开始完整运行

底座已前移 75 mm 时，先按上文取得成功的观察位 2 精定位记录。使用 `run_central_insert.py --from-grasp` 时附加 `--base-forward-75mm`，并用 `--observation-run` 指定该次记录。程序核对垫高量、前移配置、原始观察位文件及精定位状态。空爪对准和抓取分别在新观察位 3 和 2 重新取图，记录中的槽号不限定本次抓取槽。源槽有管、目标槽空闲均按本次占用复核。底座前移后的空爪对准首次测量和每次调节后均使用 0.8 秒静止采样窗口。首帧达标后，未发出运动指令的连续确认帧使用 0.2 秒窗口。若短窗口误差超限，清空连续计数，先重新获取 0.8 秒数据再决定是否调节。允许的关节变化范围为 0.002 rad，仍要求连续 3 帧各自误差和最大帧间距离均不超过 1 像素。持管后必须用现场信息核实夹持、脱槽、净空、入槽与释放。不要用计划高度代替实测距离。已持管时不可从空爪入口重启。

下例适用于前移前的布局，不能在当前前移后的工位照抄。

先核实盒 1 H8 有管、盒 2 D9 空闲、路径无干涉。执行命令并输入 `START`。空爪对准 D9 后前往 H8，240 mm 视觉伺服，220 mm 闭爪，抬升至 279 mm。确认夹稳、脱槽且沿途无干涉后输入 `D9`。悬停后输入 `D9`、空格和实际净空毫米数（扣除测量误差）。在 274 mm 停稳对中并复核后输入 `D9 Z`，竖直下降至 257 mm。持管近景复核成功后才能进入分步插入。任一阶段失败，后续阶段不启动。

```bash
../../scripts/python.sh V4 scripts/run_central_insert.py \
  --from-grasp H8 D9 \
  --observation-run output/runs/central_grasp/obs2_refined_20261213_163526 \
  --reference output/runs/central_placement/D9_tube_teach_20261213_200923/placement_reference.json \
  --execute
```

### 分步操作

- 先从侧面确认管轴竖直、管底对准空槽、夹爪和邻管有足够间隙。人员及量具退出运动范围后，在每次提示时输入 `D9 DOWN`，以 3% 速度沿同一 XY 竖直 MoveL 一次，步长最多 2 mm。检查实际位移、接触和管身姿态，再决定下一步。
- 程序按本次高位实测净空与法兰高度估算入槽起点。超过该位置一定距离后才显示松爪选项。净空误差、滑动或管身倾斜都会影响此估算。只有亲眼确认已入槽、槽位能独立支撑试管且张爪无干涉时，输入 `D9 OPEN` 原位张爪至 10 mm。禁止继续向下顶压。下降指令下限取抓取高度和分格板高度约束中较高者并预留到位容差，本次为 222 mm。程序没有自动松爪高度。
- 确认试管已留在槽内，两指已脱离，输入 `D9 UP`，保持张爪回到本次实测的对中高度。完成标志为 `insert_release_retreat_complete`。
- 发现偏移、受阻、滑动或无法确认时，在提示处直接回车停止，运动中可按 Ctrl+C 中断。异常时请求保持，不自动重试、松爪或退回。已发出张爪指令后请现场核实夹持状态。首次下发下降前会独占标记该次悬停记录，中断后禁止从原始对中目录重放。请勿删除标记强行重试。
- 每阶段独立保存输出。插管的计划、图像、开度、力反馈和结果见 `output/visual_servo/central_insert/<时间戳>/` 下的 `precheck.json`、`pick_evidence/` 和 `run_report.json`。首次启动前的源码记录及图像保持不变。

### 插管离线验证记录

2026-12-13 使用上述 D9 记录回放。起点 Z 为 257.913 mm，预检到 222 mm 并返回，采样最小关节余量约 3.87°。离线报告（`output/tests/central_insert/20261213_223553_686305/run_report.json`） 仅验证记录和运动学。未连接相机或机械臂，未验证管底间隙、松爪开度或物理落座。模拟回归 80 项通过，0 项跳过。

```bash
../../scripts/python.sh V4 scripts/run_central_insert.py \
  --upright-run output/runs/central_upright/20261213_222955_323323
../../scripts/python.sh V4 -m pytest -q -p no:cacheprovider --tb=short --show-capture=no -rs test/test_central_insert.py test/test_central_upright.py test/test_central_hover.py test/test_central_grasp.py test/test_central_placement.py test/test_transport.py
```
