# V4 眼在手上标定与盒 2 空槽粗定位

此流程已实现交互采样、离线求解、独立验证和空槽基座坐标导出。**手眼标定使用图片中的 4×11 非对称圆点板；盒体定位继续使用原有 ArUco ID 4。** 两者各有独立配置和检测代码。2026-10-15 已对用户采集的 20 组真实数据完成求解，用户明确接受本次精度，当前使用人工接受的 PARK `r02` 参数；自动评估的 r01 结果和全部误差保留，详见第 4 节。采集命令只打开腕部 D435 并读取 CAN 反馈，不发送使能或运动指令；求解、检查及坐标导出完全离线。

## 1. 当前结果及坐标约定

`data/occupancy_20261015_01/box2_red_occupancy.json` 有 **15 占用、85 空槽、0 未知**，实际输入是 2026-10-14 的原图。本次用户指定 **盒 2 F3**，该槽为空且无复核标记；已按用户要求使用保存观察位输出基座粗坐标，见第 5.1 节。不指定 `--slot` 时仍按行 `A B C D E F G H J K`、列 1～10 选择第一个无复核标记的空槽 A2。占用、未知和有 `review_reasons` 的槽不能被选中。

此前生成的 [空槽结果](../results/box2_coarse_20261015_01/box2_empty_slots.json)、[毫米坐标 CSV](../results/box2_coarse_20261015_01/box2_empty_slots.csv) 和 [槽顶标记图](../results/box2_coarse_20261015_01/box2_empty_slots_overlay.png) 包含 85 个候选。A2 在公共架体系中为 `(6.0475, 208.5925, 0) mm`，在该照片的相机系中约为 `(66.6, -50.8, 416.8) mm`。这些历史文件生成时尚无已测手眼外参，`base_xyz_m` 保持 `null`。现在已有 r02 外参，用户明确指定旧图使用保存观察位；新结果单独记录该对应关系，`synchronized_capture: false`。直接复用这组已保存位姿无需重新拍照，原同步采样入口仍检查实际反馈窗口。

`T_a_b` 将 b 系点转换到 a 系，采用列向量；所有 JSON 内部长度为米，RPY 为弧度，`R = Rz(yaw) Ry(pitch) Rx(roll)`。

| 坐标系 | 定义 |
| --- | --- |
| B：`piper_base` | 机械臂基座 |
| F：`piper_flange` | SDK `get_flange_pose()` 的法兰；不是自定义工具 TCP |
| C：`wrist_color_optical` | D435 彩色相机光学系，X 向图像右，Y 向图像下，Z 向前 |
| H：手眼圆点标定板 | 原点为编号 0 的圆心，X 沿同排圆心编号方向、Y 沿排号增加方向，Z 为右手系，指向板内 |
| M：ArUco | 黑色方码中心，解码方向 X 向右、Y 向上、Z 向印刷面外 |
| R：公共架体系 | 盒 1 A1 左上角；X 沿行，Y 沿列，Z 向上；盒 2 已包含 +190 mm 的 Y 偏移 |

核心关系为：

```text
每次标定采样：T_base_flange · T_flange_camera · T_camera_target = 固定 T_base_target
空槽定位：    p_base = T_base_flange · T_flange_camera · T_camera_marker · inv(T_rack_marker) · p_rack
```

OpenCV `calibrateHandEye` 的输入是**法兰到基座**和**标定板到相机**，返回**相机到法兰**，输入不取逆。参见 [OpenCV 手眼标定定义](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#gaebfc1c9f7434196a374c382abf43439b)。圆点板通过 `findCirclesGrid` 的非对称网格检测取得全部 44 个有序圆心，再用平面 IPPE 求位姿、检查重投影和歧义；不是将圆点当作 ArUco 解码。盒体 ArUco 原来的 IPPE_SQUARE 检测和安装几何保持原样。

手眼外参仅描述相机与法兰的刚性安装关系，因此圆点板标定完成后可用于 ArUco 盒体定位；无需测量圆点板相对盒体的位置。独立验收时则必须继续使用原位固定的同一圆点板。

当前 ID 4 位于盒 1，`DICT_4X4_50`，黑色码边长 **52.5 mm**。代码从已测四角恢复 `T_rack_marker`，保留 BR→BL→TL→TR 安装对应；标记中心在架体系为 `(12.5, -72.5, -35) mm`。盒 2 与盒 1 同向、等高、A 行前沿对齐，槽区边缘净距 65 mm。**这段固定几何和相机到法兰的外参是两个不同关系，二者都需要正确。**

占用检测在名义管口 Z=+15 mm 采样，空槽位置输出在**格栅上沿 Z=0**。输出是槽中心，不包含夹爪工具偏移、放置 RPY、释放高度、IK、可达性或避障结论。

## 2. 现场准备

圆点板参数独立保存在 [config/handeye_target.yaml](../config/handeye_target.yaml)，与 `run_profile.yaml` 指定的架体几何分开（当前为 `data/geometry/dual_aruco/rack_geometry_m.json`，旧 `data/rack_geometry.json` 保留给历史记录）。默认值来自提供的尺寸图：

| 参数 | 默认值 |
| --- | --- |
| 每排圆数 × 排数 | **4 × 11，共 44 个黑圆** |
| 同排相邻圆心间距 | **36 mm** |
| 相邻排的纵向间距 / 横向错位 | **18 mm / 18 mm** |
| 黑圆直径 | **14 mm**，不是求位姿用的点间距 |
| 板外尺寸 | **171 × 221 mm**，不是圆心范围 |

物点按米构造为 `[(2*c + r%2)*0.018, r*0.018, 0]`，其中 `c=0..3, r=0..10`。保留 OpenCV 的非对称网格编号，不按图像坐标重新排序。在用户上传的正立照片中，编号 0 位于最下排最右圆心，X 指向左、Y 指向上；画面旋转后圆心身份保持一致。程序始终在原图像素和对应彩色内参上求位姿。

采集前核对实物尺寸与上述参数一致。如果实际规格不同，复制并修改独立 YAML，用 `--target-config /绝对路径/handeye_target.yaml` 指定；每个样本会保存完整尺寸配置。同一会话不能混用不同板或旧 ArUco 样本。已用上传实物照片检测到 44 个圆心，检测图见 [圆点识别预览](../results/handeye_circles_preview/detected_board.png)；手机照片没有其对应内参，因此该预览仅显示检测点，不作为标定位姿数据。

1. 固定 D435 `801212071416` 的腕部支架，整个标定和使用期间不能松动。使用 640×480 彩色图及每次采样保存的实际内参；不混用深度相机内参或其他序列号。已有全零畸变可用于当前粗定位；若远端槽残差明显，应先复核 RGB 内参和架体实测几何。
2. 将圆点板牢固固定在相机可观察到的位置，标定采样和独立验证期间不能移动板或基座。**相机跟随手臂变化，圆点板留在原位；不要像示例照片那样一直手持。** 保持白底、黑圆和板周围白边完整可见。此时不要求画面中有盒体 ID 4。
3. 按现有硬件流程核对 Piper X / v189 / `can0` / 1 Mbit/s、工作空间和急停，先在禁用执行器或既有安全调试条件下验证读数。由操作员通过现有受控工具改变机械臂姿态，本采样命令不负责运动。不要用循环自动运行运动命令。
4. 退出其他 RealSense 所有者及自动抓放等后台运动任务。改变姿态由操作员按现有受控示教流程完成，采样期间必须停稳。V4 互斥锁只约束 V4 进程，不能阻止其他项目同时控制；交互采集窗口不能与另一个 V4 实机任务同时开启。标定只使用腕部 D435，不启动侧视 D415。
5. 使用 V4 已有 Python 环境，避免与 V1.6 同名包互相覆盖；不修改 LeRobot/ROS 环境。依赖为 `numpy/scipy/opencv-contrib-python/PyYAML`，实机采样另需现有 `pyAgxArm/pyrealsense2`。窗口使用现有 GUI 同款 `tkinter/Pillow`，需在有图形桌面的终端启动；本机已检查这些依赖可导入。

所有命令从以下目录运行：

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
```

## 3. 逐姿态采集 20～30 对图像与反馈

推荐使用交互采集窗口：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py handeye-capture-gui \
  data/handeye/circles_session_01
```

命令会打开实时 D435 彩色画面。识别到完整圆点板且位姿有效时，连接有序圆心并标记原点 0，画 **X 红、Y 绿、Z 蓝** 三根轴，显示 **44/44 圆心**、尺寸和重投影 RMS。轴表示圆点板坐标系在当前相机图像中的投影，尚不是机器人基座坐标轴。少点、遮挡或位姿有歧义时不保留上一帧的轴；画面过期、反馈不可用时禁止保存。

**板完整可见却提示找不到 44 点时**，也可能是背景候选干扰了圆点排序。例如红盒格子在灰度图中也可能被识别成圆点；“候选数大于 44”不代表找到了正确的板。检测器现已增加自动白板区域筛选，并在需要时尝试另一种网格排序方式。成功排除背景时，画面显示青色板框和“已自动排除板外背景”。原图、内参、44 点完整性和位姿误差门限不变，不会补点或用上一帧位姿充数。OpenCV 文档也说明 [CLUSTERING 对背景杂乱更敏感](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。

更新程序后需先退出旧采集窗口，再用相同会话目录启动；已保存组和编号会保留。若仍偶发失败，可在**保持标定板与基座不动**的前提下遮住附近彩色格子等干扰物，减少反光、等画面清晰后采集。不要为了改善检测挪动已经参与当前会话的板；若移动了板，需新建会话重采。

| 操作 | 效果 |
| --- | --- |
| **空格 / S**，或“采集 pose_XX”按钮 | 停稳后采集新一组，成功自动保存 `pose_01`、`pose_02`…并更新计数 |
| **R**，或“重采选中组”按钮 | 重采右侧列表中选中的组；默认选中最近成功保存的组 |
| 点击右侧已有组 | 可选更早的组，然后按 R 重采；不控制机械臂返回旧姿态 |
| **Esc / Q**，或关闭窗口 | 取消尚未完成的采样，关闭相机和反馈连接，保留已经保存的组 |

按下采集键后，画面会继续更新，程序用约 1 秒的静止窗口采集**新的同步帧和法兰反馈**。这不是直接保存按键前的一张显示截图；按键后也要保持静止。采样进行中不能排队连拍，长按快捷键不会连续增加组数。成功后右侧显示已采集组数、各组重投影 RMS 和下一编号；失败会显示原因，计数不增加。

重采使用相同组名，**新数据通过检查并保存成功后才替换原组，组数不增加**。原组备份在会话目录的 `.retakes/`，中途失败不丢弃原数据。`.pending/` 保存尚未提交的文件，不参与标定求解。如果恰好在替换途中退出，再次启动同一命令会检查恢复；求解器不会读取尚未恢复的会话。

关闭后重新运行相同命令会读取有效组并继续编号，不从 1 覆盖。编号按已有目录的最大编号递增，旧的未完成目录只占用编号、不算有效组。需要整轮重采时，改为新目录，例如 `data/handeye/circles_session_02`，旧会话保留。重采后需要重新运行 `handeye-solve`；已有外参文件不会自动更新。

单次采样命令也改为圆点板，作为替代入口，无需在交互采集后重复执行。让机械臂完全停稳，全部 44 个圆清晰、完整、不被夹爪遮挡后运行；若 `pose_01` 已存在，请换成未使用的目录名：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py handeye-capture \
  data/handeye/circles_session_01/pose_01
```

单次模式需由操作员改变姿态、停稳后，将结尾改为 `pose_02`、`pose_03` …… `pose_25`；输出必须是新目录。失败样本没有 `sample.json`，不会被求解器纳入；检查原因后使用新的姿态目录重采。交互模式会自动管理这些目录。

分布建议：覆盖观察位附近及两盒工作区域，改变距离和左右位置，并绕至少两个不平行的轴改变朝向。建议总角度跨度约 20～40°，在可达且圆点板仍完整可见的范围内取样；不要只平移、只绕一个轴旋转，或同一个位置连拍 25 次。尽量包含适度斜视，避免只采正对板面的图像；不要求机器人到本文给出的任何绝对姿态。

交互模式成功后更新列表及提示，单次模式会打印 `sample` 路径、`stationary: true` 和 `target_reprojection_rms_px`。两种模式保存相同格式：

```text
pose_01/
  wrist_original.png        # D435 原始圆点板图像
  camera_intrinsics.json    # 同次彩色流内参、序列号、帧号
  target_overlay.png        # 44 个圆心、原点 0 与 RGB 三轴，仅供核对
  sample.json               # schema v2：配对反馈、target_observation、T_camera_target
```

旧 ArUco 样本（schema v1）仍可单独求解、验证、用于盒体观察；不能追加到圆点板会话。圆点板外参报告为 schema v2，固定参考位姿字段为 `T_base_target_reference`，最终要使用的外参仍是 `T_flange_camera`。

采样采用至少 0.6 s 的完整静止窗口，要求至少 8 个新反馈，关节跨度 ≤0.002 rad、法兰位置跨度 ≤0.5 mm、姿态跨度 ≤0.005 rad。图像前后必须有反馈，间隔各 ≤150 ms；CAN 源时间戳按本机 SDK 的 Unix 秒校验，年龄 ≤250 ms，关节/法兰时间差 ≤50 ms。还检查实际法兰与关节 FK 一致。条件不满足即拒绝，不用命令位姿、轮询时刻或零值补齐。

`handeye-capture-gui` 在整个窗口生命周期内仅持有一个腕部相机所有者，预览和采样共享它；退出时关闭设备。`handeye-capture` 每次完成或失败都会关闭相机并断开自己的 CAN 连接。两种方式都不改变当前力矩保持状态。正常结束时先按 Esc/Q 关闭采集窗口，等命令退出，再按原运动工具的停止/断开流程结束，最后按现场流程断电。

## 4. 离线求解与验收

**当前使用：[PARK 参数 r02（人工接受）](../data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json)**，对应[汇总 r02](../data/calibration/handeye_wrist_d435_20261015_circles_session_01_summary_r02.json)。用户已明确表示“这个精度我接受，直接通过即可”。该版本为 `accepted: true`、`automatic_accepted: false`，`acceptance_mode: explicit_user_acceptance`；`approval` 保存接受时间、原始指令、r01 来源哈希及所接受的超限值。相机到法兰矩阵、20 组输入、重投影/位姿误差和默认门限均保持原值，本次不要求为通过而重采。独立新样本验证尚未执行，未被标记为通过。这项接受仅适用于当前 PARK 结果，不改变以后会话的自动判定。

2026-10-15 的 `circles_session_01` 已采集 20 组，原图/内参/反馈哈希、相机身份、静止配对及多轴姿态检查通过；使用 16 组拟合，`pose_05/10/15/20` 留出。首版文件保存在 `data/calibration/`：

- [PARK 参数及误差报告 r01](../data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r01.json)：包含 `T_flange_camera`，方向为腕部彩色相机光学系到 Piper 法兰系，平移单位米。
- [求解汇总 r01](../data/calibration/handeye_wrist_d435_20261015_circles_session_01_summary_r01.json)：输入列表、检查结果、超限样本，以及 TSAI/HORAUD 对照文件引用。

三种方法的自动评估 r01 均为 `accepted: false`，作为历史记录保留；下游使用上面的人工接受版本 r02。PARK 原始超限项如下，人工接受后数值不变：

| 样本 | 分组 | 位置误差 | 角度误差 | 超限项 |
| --- | --- | --- | --- | --- |
| `pose_11` | 拟合 | **5.297 mm** | 0.989° | 位置上限 5 mm |
| `pose_15` | 留出 | 3.057 mm | **2.333°** | 角度上限 2° |

拟合位置 RMS 3.286 mm，留出位置 RMS 3.167 mm；最大相对转角 63.52°。TSAI/HORAUD 与 PARK 的外参差异均小于 0.02 mm / 0.012°，也在上述两组超限。用户接受上述精度后直接采用 PARK r02，没有删除样本、重新拟合或修改默认门限。

参数文件统一采用以下命名，日期取采集当天的北京时间，版本号用于区分求解或接受状态的修订：

```text
handeye_<相机角色>_<相机型号>_<YYYYMMDD>_<标定目标>_session_<NN>_<方法>_r<NN>.json
handeye_wrist_d435_20261015_circles_session_01_park_r01.json
```

序列号、目标尺寸、帧系和每个输入文件的 SHA256 保存在 JSON 内。当前已保存自动评估 `r01` 和人工接受 `r02`；以后重新求解用 `r03`，后续依次递增，不覆盖历史文件。汇总采用相同前缀和 `summary_rNN.json` 后缀。`accepted` 决定能否用于下游，`automatic_accepted` 和 `acceptance_mode` 说明是否由用户显式接受，不仅凭文件名判断。

当前 r02 已可用于后续定位，无需重复求解。如果以后重采或补采，**先关闭交互采集窗口**，再运行以下命令生成新的自动评估结果；窗口持有会话锁期间，求解/独立检查会拒绝读取，避免重采过程中修改输入。

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py handeye-solve \
  data/handeye/circles_session_01 \
  --output data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r03.json
```

至少需要 15 个不同姿态，默认 PARK 方法；可显式选择 `--method tsai` 或 `--method horaud` 做交叉检查，并写入另一个文件。禁止覆盖已有外参，比较后再明确选用。距离小于 2 mm 且姿态差小于 2°的重复位置会被拒绝。

求解器按目录排序，**每第 5 个样本留作验证，不参与拟合**。旋转跨度不足或接近单轴运动直接报错；不自动删除不利样本。检查输出：

- 自动求解输出 `accepted: true`：训练及留出样本对固定圆点板的一致性都通过；人工接受版本另记录 `automatic_accepted: false` 和接受依据。
- `T_flange_camera`：需要保存和使用的手眼外参，平移单位 m。
- `residuals.training/validation`：每个样本的误差、最大位置误差和最大角度误差。
- 默认要求所有样本位置误差 ≤5 mm、角度误差 ≤2°。这是当前粗定位的一致性拒绝阈值，**不是已验证的槽位绝对定位精度**。

残差不合格会保存 `accepted: false` 的报告并返回退出码 2，该文件不能用于定位。格式错误、姿态退化等会直接报错，不生成有效外参。不要通过放宽门限掩盖运动、单位、圆心编号或板尺寸错误。

若后续进行独立验证，保持圆点板和基座不动，另取至少 5 个新姿态。可运行 `handeye-capture-gui data/handeye/circles_check_01` 自动编号采集，也可单次采样到该目录的 `pose_01` 至 `pose_05`；关闭采集窗口后执行下列命令。这项额外验证尚未执行，不是用户本次人工接受的前置条件：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py handeye-check \
  data/handeye/circles_check_01 \
  --handeye data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json \
  --output data/calibration/handeye_check_wrist_d435_20261015_circles_session_01_park_r02.json
```

该命令不重新拟合，也不重新估计基座下的圆点板位置。若板被挪动，此项验证自然失败；应保持它不动重采。通过后可移走圆点板，后续盒体定位只需看到原来的 ArUco。还应在盒 2 的近端、远端、四角用独立实测点核对 XYZ，尤其检查单码外推到远端的误差；低重投影误差不能代替这个检查。

## 5. 输出盒 2 空槽基座 XYZ

### 5.1 使用已保存观察位定位 F3（本次采用）

用户指令为“我之前保存了观察位位姿数据，直接用观察位位姿即可”。已从 `data/observation_setup_check_20261014.json` 的 `survey_tcp` 读取保存的 SDK 法兰位姿，与 `config/run_profile.yaml` 的 `survey_seed.tcp_pose` 一致：XYZ=`[0.295, 0.015, 0.462]` m，RPY=`[-2.595, 0.048, -1.551]` rad。直接使用记录的 XYZ/RPY；同一记录中保留三位小数的关节值仅作参考，不用其 FK 替换法兰位姿。

[观察位关联记录](../data/observation_20261014_01/saved_observation_pose.json) 将位姿来源、原图和内参用 SHA256 绑定，保存用户指令及坐标系/单位。位姿记录时间为 2026-10-14 19:20:09，原图为当天 19:36:54（均为北京时间）；本次按用户指定将观察位用于该图，结果标记 `source_type: saved_observation_pose`、`synchronized_capture: false`。它用于这张已保存图的离线粗定位，不作为手眼采样组。

**F3 槽口上表面中心在 `piper_base` 下为 `(368.812, -40.055, 52.407) mm`**。结果位于 `data/localization/box2_f3_20261015_saved_observation_r01/`：

- [完整 JSON](../data/localization/box2_f3_20261015_saved_observation_r01/box2_empty_slots.json)：`selected` 为 F3，`selected.base_xyz_m` 的单位为米；同时保留全部 85 个空槽与变换来源。
- [毫米 CSV](../data/localization/box2_f3_20261015_saved_observation_r01/box2_empty_slots.csv)。
- [F3 槽顶标记图](../data/localization/box2_f3_20261015_saved_observation_r01/box2_empty_slots_overlay.png)。

复算时使用新修订目录，保护已经生成的 r01：

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py locate-empty-slots \
  --occupancy data/occupancy_20261015_01/box2_red_occupancy.json \
  --saved-observation-pose data/observation_20261014_01/saved_observation_pose.json \
  --handeye data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json \
  --slot F3 \
  --output data/localization/box2_f3_20261015_saved_observation_r02
```

`--saved-observation-pose` 与 `--observation` 二选一，必须同时提供 `--handeye`。默认不会自动从配置补位姿；保存记录必须匹配原图、内参、原始位姿来源、机械臂配置及接受后的手眼参数。盒体定位仍采用原 ArUco ID 4，未修改其 PnP 算法、尺寸或几何。命令只做离线计算。

### 5.2 在新的观察位采集同步图像与反馈

使用当前已人工接受的 PARK `r02` 外参。由操作员把机械臂停在当前观察位，确保盒 1 原有 **DICT_4X4_50 / ID 4 / 52.5 mm** 方码清晰可见，用独立的 `capture-rack-observation` 采集**新的同步照片和法兰反馈**。下面的命令直接引用该 r02 文件；历史 r01 保持未接受状态。该入口保留原 ArUco 求位姿方法与盒体几何，不需要圆点板：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py capture-rack-observation \
  data/observation_handeye_01
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py project-boxes \
  data/observation_handeye_01/wrist_original.png \
  --camera data/observation_handeye_01/camera_intrinsics.json \
  --output data/observation_handeye_01
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py detect-occupancy \
  data/observation_handeye_01/wrist_original.png \
  --points data/observation_handeye_01/boxes_tube_top_z15mm_pixels.json \
  --box 2 --output data/occupancy_handeye_01
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py locate-empty-slots \
  --occupancy data/occupancy_handeye_01/occupancy.json \
  --observation data/observation_handeye_01/sample.json \
  --handeye data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json \
  --output data/box2_base_targets_01
```

先目视核对新投影和占用图。新图默认零 ROI 偏移，不携带旧图绑定的校正；盒 1 的 (+5,+3) px 也不能移到盒 2。若需要重新调参数，通过已有 `detect-occupancy` 参数重新生成新目录结果。

需要指定 A2 时在最后一条命令添加 `--slot A2`；如果新图显示 A2 占用、未知或需要复核，命令会拒绝。**旧占用文件不能与新拍照时的反馈混算**，即使两张图看起来相似也一样；必须按上面的步骤在同步新图上更新占用。这样不会把旧照片的相机位置与当前机械臂姿态拼到一起。

成功输出 `status: base_positions_available`，目录包含：

- `box2_empty_slots.json`：`selected.base_xyz_m` 是所选槽的基座 XYZ；`slots` 包含全部可选空槽。保存完整矩阵、相机/几何/占用/反馈/标定的来源与 SHA256。
- `box2_empty_slots.csv`：`base_x_mm/base_y_mm/base_z_mm` 是便于人工检查的毫米坐标。
- `box2_empty_slots_overlay.png`：在 Z=0 槽顶投影处标记候选和选中槽，原图保持不变。

盒 1 与盒 2 一起移动、相对关系保持固定时，可重新采图定位；单独移动盒 2 后必须更新两盒固定几何，或在盒 2 安装并测量自己的标记。相机相对法兰重新安装后必须重做手眼标定。所有结果目前仅供粗接近位置规划，目标槽的自动视觉对准及实际关节/TCP 建档仍是后续工作。

仅复现现有旧照片上的 85 个空槽和相机系坐标，无需接设备：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/v4.py locate-empty-slots \
  --occupancy data/occupancy_20261015_01/box2_red_occupancy.json \
  --output results/box2_coarse_review_02
```

用户现已提供 TCP 相对法兰 113 mm，并要求 TCP XY 对准指定槽、法兰 Z=193 mm、竖直向下及夹爪宽度 12 mm。对应独立五步运行脚本为 `scripts/run_slot_approach.py`，参数和命令见 README 的“双盒观察、占用检测与指定槽 TCP 粗接近”。按待确认的局部 `+Z` 偏移与 RPY=`[π,0,-π/2]`，最终 TCP Z=80 mm；槽面粗位置 Z 与末端运动 Z 分别保存。手眼外参仍为相机到法兰，无需将 113 mm 写进或重新求解该矩阵。

## 6. 常见拒绝原因

| 提示 | 处理 |
| --- | --- |
| `Need all 44 circles` | 完整拍到 4×11 圆点板及白边，检查遮挡、模糊、曝光和距离 |
| `Ambiguous planar circle-board pose` / `reprojection RMS` | 使用适度斜视，检查板尺寸和 RGB 内参，不强选歧义解 |
| `Target identity/size changed` | 使用新的圆点板会话目录；旧 ArUco 组或其他尺寸不能混入 |
| `Expected exactly one visible ArUco ID 4` | 这是盒体观察入口的提示；检查原方码字典、遮挡、出画和重复 ID |
| `Robot moved` / `Stale` / `FK-consistent` | 停稳、排查反馈和固件接口；不能用监视器截图或目标位姿替代 |
| `Degenerate` / `Insufficient rotation` / `Repeated poses` | 增加不同位置及多轴朝向；纯平移无法解出完整外参 |
| `Input hash mismatch` / `different images` | 使用同次采集的原图、内参、反馈和对应重新生成的投影/占用 |
| `Calibration ... differs` | 检查相机序列号、成像模式、法兰/TCP 约定、机器人配置；独立验收还检查圆点板规格 |
| `accepted: false` | 查看逐样本误差，排查板移动/松动、同步和测量问题，再新建会话采样 |
