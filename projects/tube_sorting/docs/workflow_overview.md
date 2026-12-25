# 视觉伺服模块与数据流

[操作指南](../START_HERE.md) · 本页命令从 `projects/tube_sorting/` 执行。

本文记录 2026 年 10 月 20 日的独立抓取、空槽对准和槽位任务。后续的双观察位 GUI 已将抓取和放置串联起来，见[视觉伺服主流程](../visual_servo/README.md)。Grid02 另见 [PPO 部署](../ppo/README.md)。

## 1. 独立脚本与入口

下表列出各脚本的操作范围。

| 流程 | 入口 | 当前行为与结束位置 |
| --- | --- | --- |
| 盒 2 空槽对准 | `scripts/run_slot_approach.py` | 空槽定位、粗接近、视觉对准、保存姿态；人工装配后返回保存的 XY 和姿态，在法兰高度 200 mm 处保持 |
| 盒 1 独立抓取 | `scripts/run_grasp.py` | 有管槽定位、持续跟踪、粗接近、两阶段视觉对准、下降闭爪和抬升；不执行放置 |
| 基于槽位记录的完整任务 | `scripts/v4.py run`、`simulate` | 根据槽位记录执行抓取、转运、释放、按压和返回；实机运行还需要有效模型、工具参数和预生成路线 |

独立空槽对准流程没有直接调用独立抓取流程。两者复用观察、占用识别、标定和硬件基础模块。连续任务由 GUI 控制器编排。

## 2. 代码结构与模块职责

```mermaid
flowchart TD
    GUI["visual_servo/interface · 操作界面"] --> Flow["visual_servo/workflow · 任务编排"]
    Flow --> Settings["common/workflow · 配置和参数检查"]
    Flow --> Vision["common/vision · 槽位定位和管口跟踪"]
    Vision --> Cal["common/calibration/camera · 标定与坐标变换"]
    Flow --> Motion["common/motion · 路径准备与执行"]
    Motion --> Kin["common/kinematics · 正逆运动学"]
    Motion --> HW["common/hardware · 机械臂和相机"]
    Flow --> Records["common/recording · 运行记录"]
```

| 模块 | 主要职责 | 具体实现方法 |
| --- | --- | --- |
| [visual_servo/interface/](../visual_servo/interface/) | 命令行、实时预览、标注、人工确认 | 使用 `argparse` 解析参数，Tkinter 提供窗口，通过回调更新图像和阶段状态 |
| [visual_servo/workflow/](../visual_servo/workflow/) | 阶段编排、流程分支、失败收尾 | 顺序调用功能模块；检查进入下一阶段的条件，维护报告并捕获异常 |
| [common/calibration/camera/](../common/calibration/camera/) | 手眼标定、ArUco 位姿、坐标变换 | OpenCV 求解、SciPy 旋转处理、齐次变换及来源一致性检查 |
| [common/vision/observation/](../common/vision/observation/) | 槽位投影、占用识别、空槽定位、边界检测 | CAD 几何、PnP、HSV 阈值、透视校正、梯度和鲁棒直线拟合 |
| [common/vision/grasp/](../common/vision/grasp/) | TAPIR 跟踪、管口测量、抓取辅助 | 多点跟踪、部分仿射 RANSAC、浅色管口椭圆拟合、跟踪状态恢复 |
| [common/kinematics/](../common/kinematics/) 和 [common/motion/](../common/motion/) | 运动学、路径预检、分段执行 | MDH 正运动学、多初值数值逆解、路径采样和关节连续性检查 |
| [common/hardware/](../common/hardware/) | 相机、CAN、机械臂、夹爪 | 驱动适配、图像与反馈配对、设备互斥、故障与反馈时效监控 |
| [visual_servo/slot_teaching/](../visual_servo/slot_teaching/) | 逐槽示教记录 | 保存实际关节角、末端位姿、盒架与工具身份，并区分模拟和实机记录 |
| [visual_servo/placement/](../visual_servo/placement/)、[common/pressing/](../common/pressing/) | 完整任务中的放置和按压 | 使用记录的槽轴线及工具接触几何，执行预设运动段 |
| [common/recording/](../common/recording/) | 记录与追溯 | JSON、JSONL、CSV、图像、SHA256、异步媒体写入及备用日志 |
| [common/inventory/](../common/inventory/) | 完整任务的预期库存 | 根据指令执行结果更新状态，不自动认定实物操作成功 |
| [visual_servo/recovery/](../visual_servo/recovery/) | 完整任务异常收尾 | 记录失败并请求必要的保持处理，不自动重抓或重试整个任务 |

`scripts/` 中的主要入口脚本只负责导入包内的 `main()`。具体参数解析位于 [visual_servo/interface/](../visual_servo/interface/)，操作顺序主要位于 [visual_servo/workflow/](../visual_servo/workflow/)。

## 3. 共用基础流程

### 3.1 配置加载与启动检查

通用配置为 [config/run_profile.yaml](../config/run_profile.yaml)，包括机械臂型号、固件、CAN 通道、相机参数、保存观察位、运动学模型及通用运动参数。

独立流程使用各自的配置文件：

- 空槽对准：[config/slot_approach.yaml](../config/slot_approach.yaml)。
- 独立抓取：[config/grasp_only.yaml](../config/grasp_only.yaml)。
- 人工视差示教：[config/placement_teaching.yaml](../config/placement_teaching.yaml)。

`Config.load()` 读取指定主配置并应用调用方覆盖值；`baseline_v1_6.yaml` 的路径记录在配置来源信息中，不会自动合并为当前运行参数。配置对象提供项目相对路径解析和内容指纹。

独立抓取先加载空槽配置中的观察、双码定位和占用设置，再覆盖抓取高度、姿态和开度，同时关闭放置伺服与装配演示。连接设备前会检查配置格式、参数范围、手眼标定接受状态等条件。

主要源码：[common/workflow/config.py](../common/workflow/config.py)、[visual_servo/workflow/grasp_only.py](../visual_servo/workflow/grasp_only.py)。

### 3.2 设备所有权与相机采集

`DeviceLease` 使用 `data/.physical-runtime.lock` 和文件锁，避免遵守同一锁约定的 V4 进程同时占用物理设备。

独立流程绑定指定序列号的 D435，采集原始 `640×480` 彩色图像。连接时先启动相机并核验相机签名，再初始化机械臂。当前定位主要使用彩色图像、CAD 和手眼外参，不依赖深度图测距。

`LiveCamera` 在需要时通过后台线程持续读取相机，向处理和预览提供新鲜帧，避免窗口与算法分别启动独立相机流。

### 3.3 静止图像与实际反馈配对

程序将图像与采集时的实际法兰反馈关联，不直接使用已发送的目标位姿代替实际位姿。

- `acquire_pair()`：在静止采集窗口中获取图像与反馈。
- `acquire_settled_pair()`：维护滚动窗口，丢弃运动期间的旧数据，等待出现合格静止窗口。
- `stationary_pair()`：统一检查时间、反馈新鲜度和静止质量，选择与图像时间最近的实际法兰位姿。

采集循环通常等待约 0.8 秒的窗口；底层配对校验要求至少 8 组反馈，时间跨度不少于 0.6 秒。主要门限如下。

| 检查项 | 当前要求 |
| --- | --- |
| 反馈时间 | 持续递增，反馈年龄通常不得超过 0.25 秒 |
| 图像关联 | 图像位于反馈窗口内，前后包围反馈满足时间间隔要求 |
| 关节与法兰反馈源时间差 | 不超过 50 ms |
| 窗口内位置跨度 | 不超过 0.5 mm |
| 窗口内姿态跨度 | 不超过 0.005 rad |
| 窗口内任一关节跨度 | 不超过 0.002 rad |

同时检查实际法兰反馈与 SDK 正运动学的一致性。原始图像、内参、反馈及质量信息一并保存。

主要源码：[common/hardware/handeye_capture.py](../common/hardware/handeye_capture.py)、[common/calibration/camera/records.py](../common/calibration/camera/records.py)。

### 3.4 双码占用位姿与左码槽位位姿

当前同一张观察图生成两套独立盒架位姿：

| 位姿来源 | 输入 | 主要用途 |
| --- | --- | --- |
| ID 4＋ID 3 双码 | 8 个角点 | 管口平面投影及两盒占用识别 |
| 仅左侧 ID 4 | 4 个角点 | 槽面投影、目标基座坐标及默认粗接近几何 |

检测使用 `DICT_4X4_50` 字典，角点进行亚像素细化，图像边缘最小距离设为 1 px。求解时先对平面点进行中心化，再使用 IPPE 获得候选解，通过 LM 优化后恢复到原盒架坐标系。

程序检查正深度、朝向、重投影误差和候选解歧义。当前双码必须同时有效，每个码的重投影 RMS 不超过 1 px；左码解单独检查。两种结果不平均，也不自动增加像素补偿。

主要源码：[common/calibration/camera/rack_pose.py](../common/calibration/camera/rack_pose.py)、[common/workflow/slot_approach_common.py](../common/workflow/slot_approach_common.py)。

### 3.5 两盒占用识别

占用检测采用单帧 HSV 红色像素比例法，不依赖神经网络分割。

1. 根据盒架位姿和 CAD 槽位，将管口平面的槽中心投影到原图。
2. 使用 HSV 阈值生成红色掩膜。
3. 在各槽附近建立半径为局部槽距 30% 的圆形采样区域。
4. 红色像素比例达到 50%，判为有管。

默认红色阈值为 `H≤12` 或 `H≥168`，同时要求 `S≥80`、`V≥40`。采样区域裁切或像素不足时标记为未知；比例处于阈值附近 ±0.10 范围时附加复核标记。

当前盒 1 采样偏移为 `[5, 3]` 像素，盒 2 为 `[0, 0]`。偏移只调整颜色采样位置，不修改几何投影点。目标选择只接受没有复核标记的明确结果。

主要源码：[common/vision/observation/red_occupancy.py](../common/vision/observation/red_occupancy.py)。

### 3.6 坐标变换与法兰、TCP 的区别

代码约定 `T_a_b` 将 b 坐标系中的点变换到 a 坐标系；长度单位为米，角度单位为弧度，姿态旋转顺序为 `Rz(yaw)·Ry(pitch)·Rx(roll)`。

设观察时实际法兰变换为 `G_observe`，手眼外参为 `E=T_flange_camera`，观察时 PnP 结果为 `P_observe=T_camera_rack`，则：

```text
T_base_rack = G_observe · E · P_observe
```

移动后，使用当前实际法兰变换 `G_current` 计算当前相机中的盒架位姿：

```text
T_current_camera_rack = inverse(G_current · E) · T_base_rack
```

近景槽位投影沿用观察时确定的盒架基座位姿，不在每张近景图上重新检测 ArUco。该方法依赖盒架、机器人基座及相机安装在运行期间保持固定。

SDK 的 TCP 偏移保持为零，命令及运动学预检中的末端位姿实际上以法兰为参考。应用层单独计算法兰到物理夹持点的 113 mm 偏移，避免重复补偿。本文中的 193、195、200 mm 等高度均为基座系法兰高度，不是夹爪尖端高度。

## 4. 盒 2 空槽对准流程

主要编排：[visual_servo/workflow/slot_approach.py](../visual_servo/workflow/slot_approach.py)。

### 4.1 默认阶段顺序

```mermaid
flowchart TD
    A[闭爪 0 mm，移动到观察位] --> B[静止配对采图]
    B --> C[双码占用识别，左码槽位定位]
    C --> D[确认盒 2 目标空槽]
    D --> E[完整路径预检与粗接近]
    E --> F[开爪 40 mm，核验到位]
    F --> G[停稳采图，检测下边界中点]
    G --> H{连续两次达到像素容差}
    H -->|否| I[PD 修正 XY]
    I --> G
    H -->|是| J[保存实际对准姿态]
    J --> K[MoveL 抬升至 250 mm]
    K --> L[MoveJ 回保存观察位]
    L --> M[开爪 15 mm，人工装配并确认]
    M --> N[闭爪 7 mm]
    N --> O[返回保存 XY 和姿态，法兰 Z 为 200 mm]
    O --> P[保持并结束]
```

### 4.2 目标选择与粗接近

`empty_candidates()` 检查盒 2 的 100 个槽位是否完整、是否重复，以及占用布尔值与状态是否一致。只有 `occupied=False` 且没有复核原因的槽位可以作为目标。

`target_from_slot()` 使物理 TCP 的 XY 对准槽中心，同时独立约束法兰 Z 和姿态。当前目标法兰 Z 为 193 mm，RPY 为 `[π, 0, −π/2]`，粗接近完成后的开度为 40 mm。

粗接近先规划运输高度调整、目标上方转移和最终下降等笛卡尔运动段，整条候选路径通过逆解、限位与连续性检查后再执行。当前观察速度为 30%，粗接近各段速度为 40%。

到位检查先等待静止窗口，再核验物理 TCP 的 XY、法兰 Z、姿态和夹爪开度。默认位置容差为 1.5 mm，姿态容差为 0.02 rad，开度容差为 1 mm。

### 4.3 下边界中点检测

控制特征是目标槽下边界与左右侧边的两个交点之间的中点。

首先根据当前投影和槽面几何建立单应变换，将目标附近四个槽距范围校正为 `320×320` 图像，每槽距为 80 像素。公共预处理为：

```text
原始彩色图像 → 透视校正 → 灰度 → CLAHE → 轻度反差锐化
→ 5×5 高斯平滑（σ=0.8）→ Sobel 水平、竖直梯度
```

CLAHE 参数为对比度限制 1.5、分块 `4×4`；锐化量为 0.5、模糊尺度 σ=1。当前生产检测不使用红色或暗区域内容掩膜，有效区域掩膜只表示原图覆盖范围。

| 部位 | 方法 | 关键检查 |
| --- | --- | --- |
| A～J 行下边界，行号跳过 I | 在搜索带内拟合横向亮暗梯度 | 支持率、缺口、拟合残差及多线歧义 |
| K 行下边界 | 跟踪内部竖向分隔线，检测连续衰减终点，跨列一致拟合 | 至少三列一致终点、跨度、斜率与残差；每列最多贡献一个点 |
| 常规左右侧边 | 全图可见列带中的竖向梯度脊线；参数投票、加权拟合 | 每侧选择质量合格且评分最高的一条线，检查跨行支持与残差 |
| 第 1 列左侧、第 10 列右侧 | 检测多行横向分隔线外侧终点，再鲁棒拟合 | 真正终止于可见区域内部的端点、至少三行支持及足够跨度 |

K1、K10 的外侧边拟合排除 K 行，避免下边界和侧边重复依赖末行的不可靠证据。程序按槽位固定选择方法，选定方法证据不足时拒绝，不自动改用另一种方法。

最终在校正平面求两个交点、检查槽宽和中心位置，再计算中点并映回原图。不能把剩余可见线段的中点当作完整下边界中点。

当前下边界搜索中心位于槽中心下方 `0.482` 个槽距，上下搜索半宽为 `0.45` 个槽距；侧边交点宽度上限为 90 个校正像素，中点横向偏离搜索中心不得超过半个槽距。

主要源码：[target_boundary.py](../common/vision/observation/target_boundary.py)、[slot_global_sides.py](../common/vision/observation/slot_global_sides.py)、[slot_endpoint_sides.py](../common/vision/observation/slot_endpoint_sides.py)、[slot_tracked_lower.py](../common/vision/observation/slot_tracked_lower.py)。

### 4.4 停稳采图的 PD 对准

每轮先获取静止图像和反馈，再更新投影、检测下边界中点、计算误差，最后发送一次 XY 修正。高度、姿态和开度保持受约束。

```text
e = 当前检测中点 − 示教期望点
control = Kp · e + Kd · Δe/Δt
ΔXY = [[0, -1], [-1, 0]] · control
```

这里使用固定轴映射，没有进行深度换算或图像雅可比求逆。微分项不能使修正方向与比例项相反。

| 参数 | 当前配置 |
| --- | --- |
| 比例增益 Kp | 0.00012 m/px |
| 微分增益 Kd | 0.000005 m·s/px |
| 单步长度 | 0.5～5 mm |
| 相对粗位置的 XY 偏移半径 | 不超过 20 mm |
| 对准容差 | u、v 两方向绝对误差均不超过 3 px |
| 连续对准次数 | 2 次 |
| 轮数与时间预算 | 最多 40 轮、180 秒 |
| 伺服速度 | 30% |

单步发送后不等待完整到位验收，而是在下一轮静止采样中检查实际响应。位移不足时有限度放大步长；真实运动后误差明显增大时，有限次数回退到已测得的位置。检测点相对几何投影的变化过大时，也会终止以避免跟到相邻槽。

整理时 `placement_parallax_latest.json` 实际指向的参考为：

```text
版本：20261019_171528_630994_box2_H2_placement_parallax.json
夹爪中心：[340, 334]
目标相对偏移：[-2, -17]
期望下边界中点：[338, 317]
示教条件：法兰 193 mm，开度 30 mm
实际伺服条件：法兰 193 mm，开度 40 mm
```

配置允许沿用不同开度的参考，并在报告中标记开度迁移未验证。旧文档中的其他像素值不代表此时实际加载的参考。

主要源码：[visual_servo/workflow/placement_servo.py](../visual_servo/workflow/placement_servo.py)。

### 4.5 保存姿态与人工装配后的返回

对准成功后先保存 `aligned_pose.json`，记录实际法兰 XYZ/RPY、六关节角的弧度与角度值、物理 TCP 坐标、开度、反馈时间和最终像素误差。保存失败时不离开对准位。

随后保持实际 XY/RPY，以 MoveL 抬升至法兰 250 mm；验证后 MoveJ 回保存观察位。观察位核验通过后开爪 15 mm，等待人工装配和 Enter 确认，再闭爪 7 mm。

返回目标使用保存的 XY/RPY，但法兰 Z 改为 200 mm，重新规划并核验该高度下的关节目标。193 mm 时的关节记录只用于保存原始证据，不直接作为 200 mm 的关节目标。

到 200 mm 后保持并结束。此入口不继续下降、不释放试管、不按压，也不自动回零。

主要源码：[visual_servo/workflow/placement_demo.py](../visual_servo/workflow/placement_demo.py)。

### 4.6 其他运行模式

| 模式 | 行为 |
| --- | --- |
| `--observe-only` | 实际移动到观察位，配对采图并生成投影，不粗接近 |
| `--coarse-only` | 实际粗接近，投影槽面 Z=0 中心，跳过边界检测、伺服和装配演示 |
| `--replay-observation` | 只读已有观察数据，检查感知结果和路径，不连接设备 |

位置参数形式如 `run_slot_approach.py H2` 会直接进入实机运行；`--observe-only` 和 `--coarse-only` 同样包含实际运动。

## 5. 盒 1 独立抓取流程

主要编排：[visual_servo/workflow/grasp_only.py](../visual_servo/workflow/grasp_only.py)。

### 5.1 默认阶段顺序

```text
观察位采图与两盒占用识别
→ 确认盒 1 指定槽有管且无需复核
→ 初始浅色管口椭圆检测
→ 规划接近路径
→ 初始化 TAPIR、预热、等待新鲜测量
→ MoveJ 到法兰 225 mm
→ 开爪 30 mm
→ MoveL 到法兰 195 mm，途中持续跟踪
→ 30 mm 开度预对准
→ 13 mm 开度精对准
→ 预检下降和抬升路径
→ 停止视觉线程
→ 竖直下降 16 mm
→ 以 7 mm 为目标闭爪
→ 竖直抬升 30 mm
→ 保持并结束
```

当前 MoveJ 高位接近与 MoveL 下降默认均为 5%；XY 伺服为 30%，抓取下降为 10%，抬升为 20%。抓取姿态来自主配置中盒 1 的示教姿态，单独区别于盒 2 放置姿态。

### 5.2 源目标定位与接近路径

`perceive_source()` 复用共用观察与占用方法，要求盒 1 的 100 个槽位记录完整，目标明确为有管且没有复核标记。

默认粗位置使用左侧 ID 4 几何，管口搜索先验由投影获得；邻近投影点间距用于估计局部像素槽距，进而调整检测范围和尺寸限制。

接近规划先求法兰 225 mm 的高位逆解，再检查到 195 mm 的竖直路径。高位逆解优先使用靠近目标的源盒角点示教关节角及当前关节角作为初值。MoveJ 的名义关节插值用于限位检查，不等于已经认证的 SDK 实际轨迹。

主要源码：[common/vision/observation/grasp_source.py](../common/vision/observation/grasp_source.py)、[common/vision/grasp/approach.py](../common/vision/grasp/approach.py)。

### 5.3 TAPIR 多点跟踪

TAPIR 在管口中心与两圈环形位置自动建立通常为 17 个查询点。逐帧推理获得查询点位置和可见性后，利用部分仿射 RANSAC 估计中心、尺度及内点信息。

初始化、三帧预热和后续推理由同一个视觉线程执行。预热后重新初始化，避免预热产生的人工帧历史影响正式因果状态。默认冷启动预算为 30 秒，运行结果时效仍为 0.25 秒。

默认抓取中，TAPIR 只提供搜索先验和尺度，控制中心由当前帧椭圆检测产生；`--tracking-only` 模式才直接输出跟踪预测中心。

主要源码：[common/vision/grasp/tapir_driver.py](../common/vision/grasp/tapir_driver.py)、[common/vision/grasp/rim_stream.py](../common/vision/grasp/rim_stream.py)。

### 5.4 浅色管口 RANSAC 椭圆检测

`RimCenter` 依据跟踪先验及像素槽距确定区域，具体步骤如下：

1. 根据亮度和 B、G、R 通道比例提取浅色区域。
2. 进行 3×3 形态学闭运算。
3. 合并浅色掩膜边缘及其附近的灰度 Canny 边缘。
4. 按独立轮廓分组，避免跨相邻试管混合采样。
5. 在轮廓内进行 RANSAC 椭圆拟合，使用内点细化并重新校验。
6. 检查中心身份范围、尺寸、轴比、内点、弧覆盖率和置信度。
7. 检查椭圆外侧红色支持和四象限支持，拒绝被图像或 ROI 裁切的管口。

当前至少要求 12 个内点、160° 弧覆盖，轴比不小于 0.42；外围红色支持比例至少为 0.60，最弱象限支持至少为 0.25。

默认模式检测失败时停止，不将 TAPIR 预测中心直接替代实际管口测量。

主要源码：[common/vision/grasp/rim.py](../common/vision/grasp/rim.py)、[common/vision/grasp/rim_detection.py](../common/vision/grasp/rim_detection.py)。

### 5.5 两阶段图像雅可比对准

抓取与放置使用不同控制方法。抓取期望中心为 `[339, 336]`，根据配置矩阵求解：

```text
e = 当前管口中心 − 期望中心
ΔXY = −inverse(J) · e

J = [[-185.55, -5450.95],
     [-4173.0,  -106.1]]  # px/m
```

| 阶段 | 夹爪开度 | 达标条件 |
| --- | --- | --- |
| 预对准 | 30 mm | 中心误差欧氏距离不超过 10 px |
| 精对准 | 13 mm | 中心误差欧氏距离不超过 3 px |

常规最大步长为 2 mm；误差不超过 12 px 时使用 1.2 mm 上限，精对准还受 1.5 mm 上限约束。总修正路径长度不超过 30 mm，精对准阶段累计路径不超过 6 mm。

移动保持初始法兰 Z/RPY，执行后验证实际位姿和开度，并要求下一次测量来自移动之后的新帧。抓取按单帧误差欧氏距离判断各阶段收敛，区别于放置的双轴容差及连续两次确认。

像素参考与响应矩阵继承自 V1.6，配置标记为尚未针对当前安装验证。

### 5.6 下降、闭爪和抬升

精对准后先对下降和抬升两段一起进行连续逆运动学预检，再停止视觉线程并执行抓取。名义法兰高度为：

```text
195 mm → 下降 16 mm 至 179 mm → 抬升 30 mm 至 209 mm
```

闭爪目标为 7 mm。试管可能使夹爪停在更大的实际开度；当前 `grasp=True` 分支发送夹爪命令并等待稳定，没有调用底层保留的完整接触力与持管分类逻辑。

因此 `completed` 表示既定操作完成，`physical_outcome` 仍为 `unverified`。

### 5.7 分阶段模式与遮挡恢复

| 模式 | 行为 |
| --- | --- |
| `--observe-only` | 观察、占用检查和初始管口处理，不粗接近 |
| `--align-only` | 完成两阶段对准后结束，不下降抓取 |
| `--project-only` | 不加载 TAPIR、不检测椭圆；粗接近后按实际反馈投影架体系 Z=15 mm 的管口点 |
| `--tracking-only` | 仅 TAPIR 跟踪，到粗位置后结束，不进行 XY 伺服或抓取 |
| `--replay-image` | 使用指定原图、中心先验和槽距离线检测椭圆 |
| `--replay-observation` | 复用已保存观察，检查源目标、初始处理和粗路径 |

`--project-only` 显式采用左码几何和放置姿态。`--tracking-only` 的粗位置默认仍使用左码几何，但跟踪种子使用双码 Z=15 mm 投影。

跟踪模式专有的遮挡恢复顺序为：

```text
连续帧确认遮挡
→ 冻结最近有效无遮挡帧、配对反馈和 TAPIR 状态
→ 保持并停稳
→ 在 0 mm 与 40 mm 两档开度间切换
→ 沿近期实际关节历史反向返回该帧对应位置
→ 在视觉线程中恢复 TAPIR 状态
→ 连续确认新鲜无遮挡跟踪
→ 继续原运动目标
```

切档和返回期间暂停推理、保持相机采集。到达粗位置后，按指定最终开度设置夹爪，默认 40 mm，随后不再自动切档。该恢复不是整个抓取任务重试，也没有接入默认椭圆抓取模式。

主要源码：[common/vision/grasp/jaw_switch.py](../common/vision/grasp/jaw_switch.py)、[common/vision/grasp/tracking_recovery.py](../common/vision/grasp/tracking_recovery.py)、[common/hardware/tracking_feedback.py](../common/hardware/tracking_feedback.py)。

## 6. 运动规划与硬件执行

### 6.1 正逆运动学

`PiperModel` 使用主配置中六轴 MDH 参数计算正运动学，可在不连接 CAN 的条件下预检。

`MultiSeedIK` 调用 SciPy 有界最小二乘。残差包含位置误差，以及按特征长度缩放的旋转向量误差；尝试当前关节、示教关节及扰动初值，并检查：

- 关节限位。
- 位置误差与姿态误差。
- 数值雅可比条件数，当前上限为 30。
- 连续采样点的关节跳变，当前最大单关节变化门限为 0.35 rad。

常规路径平移采样间距为 2 mm，伺服与示教中的部分预检使用更细间距。逆解容差与最终硬件到位容差分别设置，不能混为同一个验收值。

### 6.2 预检与实际执行的关系

放置粗接近采用分段 MoveL，抓取接近采用 MoveJ 到高位后 MoveL 下降。常规 `execute_prepared()` 使用各段终点交给 SDK 执行，预检采样点主要用于证明该候选路径的运动学连续性；仅明确启用 `stepped` 的阶段逐点执行。

报告中的 `collision_certified=False` 表示当前检查没有包含环境碰撞认证。MoveJ 名义关节采样也不能等同于 SDK 实际时间轨迹。

主要源码：[common/kinematics/model.py](../common/kinematics/model.py)、[common/kinematics/kinematics.py](../common/kinematics/kinematics.py)、[common/motion/service.py](../common/motion/service.py)。

### 6.3 反馈监控与取消

`PiperAdapter` 将流程使用的接口转换为 SDK 关节运动、线性运动、夹爪命令和实际反馈。`PlacementFeedbackGuard` 通过独立线程检查机械臂状态、六关节驱动故障、使能状态、反馈时间戳推进及运行预算。

独立抓取的监控还检查视觉结果有效性，并在需要时记录实际关节历史。取消、故障和超时都可以中止后续阶段；到位精度、静止图像质量和后台反馈监控是分开的检查。

## 7. 标定与人工示教

### 7.1 眼在手上的手眼标定

`solve_handeye()` 求解眼在手上的 `AX=XB` 问题，支持 OpenCV Park、Tsai 和 Horaud 方法。当前运行配置选用已接受的 Park r02 标定文件。

代码至少要求 15 个不同姿态，并检查旋转激励是否充分。每第 5 个样本预先留作验证，不参与拟合。根据各次观测计算固定标定板在基座系中的一致性，分别输出训练和验证残差。

自动接受门限为最大平移残差 5 mm、最大旋转残差 2°。运行时同时校验相机签名、机械臂配置、坐标系和接受状态；静态一致性残差不直接等于绝对定位精度。

主要源码：[common/calibration/camera/handeye.py](../common/calibration/camera/handeye.py)。

### 7.2 夹爪中心标定

`record_gripper_center.py` 只采集腕部相机，不连接 CAN。操作者在原始图像上选择夹持中心，冻结图像并确认适用高度、姿态、开度和目标平面后保存。

中心文件保存像素坐标、相机签名、适用条件和图像来源。人工输入的适用条件不是机器人实时测量反馈。

### 7.3 放置视差示教

独立示教用于记录物理对准时，下边界中点在图像中的期望位置。当前顺序为：

```text
观察与空槽检查
→ 观察位开爪 15 mm，人工装配并在终端确认
→ 闭爪 7 mm，粗接近至法兰 210 mm
→ D/A、W/S 调整基座 XY
→ O 键开爪至 30 mm，并锁定 XY
→ Z 键下降至 193 mm，停稳后冻结图像
→ 点击槽下边界中点、确认并保存
```

默认 XY 步长为 0.5 mm，可调整至 0.1～5 mm；范围限制为初始位置周围 30 mm。单步从实际反馈生成目标，发送后不等待每步完整到位；开爪、下降和冻结采图仍分别检查阶段及反馈条件。

保存关系为：

```text
target_minus_gripper_offset_uv = aligned_target_feature_uv − gripper_center_uv
desired_target_feature_uv = gripper_center_uv + target_minus_gripper_offset_uv
```

示教记录区分 210 mm 的物理对准阶段与 193 mm、30 mm 开度的图像采集阶段，保存对应反馈和来源哈希。高度、姿态或相机不一致时拒绝使用；开度迁移需要显式配置并留下未验证标记。

主要源码：[visual_servo/workflow/placement_teaching.py](../visual_servo/workflow/placement_teaching.py)、[visual_servo/interface/placement_teaching.py](../visual_servo/interface/placement_teaching.py)、[scripts/calibration/README.md](../scripts/calibration/README.md)。

## 8. 基于槽位记录的完整任务框架

### 8.1 编排顺序与输入要求

`TaskRunner` 使用独立的完整任务顺序：

```text
绑定目标槽记录、工具参数和预生成路线
→ 将源槽与目标槽库存标记为不确定
→ 抓取源管
→ 转运至目标记录的槽轴线
→ 下降并释放
→ 抬升，空夹爪闭合
→ 执行一次几何按压并退回
→ 返回观察位
→ 保存任务结果和预期库存
```

实机初始化先检查目标槽示教记录、工具与盒架身份、路线缓存及学习模型，再连接设备。路线缓存绑定记录、工具配置、运动参数指纹和执行后端，实机不能直接使用模拟记录。

默认 `run_profile.yaml` 中 `grasp.center_model` 和 `pressing.tool_profile_id` 为空，因此完整实机入口仍需要补齐这些输入及有效路线。模拟入口会创建明确标记为 simulation 的输入和结果，并使用隔离的数据路径。

### 8.2 学习中心、放置与按压

| 功能 | 完整任务中的实现 |
| --- | --- |
| 中心测量 | `LearnedCenter` 在局部 ROI 上执行 ONNX 推理，通过 DSNT 热图概率期望解码坐标，并检查可见性 |
| 槽位放置 | 保持保存槽轴线的 XY/RPY，接近后进入低速下降区域，再执行开爪释放 |
| 几何按压 | 根据工具接触点偏移计算 TCP 目标，先抬升、调整接触位置、闭合空爪，再按预定高度与步长下压、停留、退回 |
| 库存 | 完成后记录源槽预期为空、目标槽预期有管；失败时保留未知，始终标明由指令推导且实物未验证 |

完整任务的放置不运行独立空槽入口中的下边界 PD 伺服，抓取也没有直接切换成独立入口的传统椭圆方案。当前按压不含落座成功分类，完整任务不自动重抓或自动重试。

`common/vision/grasp/learning.py` 提供人工复核数据校验、训练和 ONNX 导出，模型具有热图、轮廓及可见性输出，并检查训练、验证、测试数据隔离。这部分没有参与独立的传统椭圆检测入口。

主要源码：[visual_servo/workflow/runner.py](../visual_servo/workflow/runner.py)、[visual_servo/interface/runtime.py](../visual_servo/interface/runtime.py)、[common/vision/grasp/center.py](../common/vision/grasp/center.py)、[visual_servo/placement/service.py](../visual_servo/placement/service.py)、[common/pressing/service.py](../common/pressing/service.py)。

## 9. 运行记录、异常处理与结果含义

### 9.1 独立流程的证据文件

每次运行使用新的目录，不覆盖历史记录。

| 内容 | 典型文件或目录 |
| --- | --- |
| 阶段、状态、错误、清理结果 | `run_report.json` |
| 原始图像、内参与实际反馈 | `observation/`、`current/`、`current_view/` |
| 双码和左码位姿 | `rack_pose.json`、`slot_projection_pose.json` |
| 占用与目标几何 | `occupancy/`、`localization/`、`target_pose.json` |
| 运动学预检 | `approach_plan.json`、`pick_plan.json` |
| 放置逐轮证据 | `servo/step_*/`、`servo/servo_report.json` |
| 抓取跟踪及测量 | `tracking.jsonl`、`vision/`、根目录 `servo_report.json` |
| 对准时实际姿态 | `aligned_pose.json` |
| 人工装配与返回 | `placement_demo.json`、`return_to_observation_plan.json`、`return_to_alignment_plan.json` |

完整任务使用 `TaskRecorder`，另存 `manifest.json`、`summary.json`、`events.jsonl`、`telemetry.csv`、`frames.jsonl` 和媒体资源。其有界队列异步写入图像，并保留失败前约两秒的图像上下文；关键释放、按压意图在动作前记录。主记录失败时尝试写入系统临时目录中的备用日志。

### 9.2 失败和资源清理

独立流程在异常时记录失败阶段和原因。在状态健康、关节使能且反馈新鲜的条件下，请求当前关节位置保持，再关闭视觉线程、相机、CAN 通信和设备锁。

清理会分别尝试释放各资源，某一项失败不会阻止其他项释放；清理错误继续写入报告。退出不自动回零、失能或复位控制器。

### 9.3 几种结果状态不能等同

| 状态 | 实际含义 |
| --- | --- |
| 占用结果明确 | 当前单图满足颜色比例规则，且没有复核标记 |
| 边界 `candidate` | 当前图像拟合及几何筛选通过 |
| 视觉 `aligned` | 检测特征满足所用示教像素容差 |
| 流程 `completed` | 预定软件阶段执行完成 |
| 实物成功 | 仍需独立验证，当前流程不会由以上状态自动推断 |

边界输出仍保留 `slot_identity_verified=False`、`plane_verified=False`、`servo_ready=False` 等标记；当前放置伺服实际依据 `candidate` 和误差条件运行，没有把这些标记作为进入伺服的硬门限。这表示代码已把候选特征接入控制，但没有实现独立的槽位身份与物理平面验证。

主要源码：[common/recording/service.py](../common/recording/service.py)、[common/hardware/slot_approach.py](../common/hardware/slot_approach.py)、[common/hardware/placement_feedback.py](../common/hardware/placement_feedback.py)。

## 10. 测试入口与阅读顺序

测试使用 pytest，位于 `test/`。从 单管分拣目录运行：

```bash
../../scripts/python.sh V4 -m pytest test -q
```

缺少可选依赖、显示环境或本地数据时，部分用例会跳过；具体跳过原因应以实际测试输出为准。本文未运行上述命令，不引用历史通过数量作为本次验证结果。

推荐按以下顺序阅读源码：

1. `visual_servo/interface/slot_approach_cli.py`、`visual_servo/interface/grasp_cli.py`：确定参数与模式。
2. `visual_servo/workflow/slot_approach.py`、`visual_servo/workflow/grasp_only.py`：查看阶段顺序和分支。
3. `common/workflow/slot_approach_common.py`、`common/vision/observation/grasp_source.py`：理解共用几何和目标选择。
4. `common/vision/observation/target_boundary.py`、`common/vision/grasp/rim.py`、`common/vision/grasp/rim_stream.py`：查看图像测量与跟踪。
5. `visual_servo/workflow/placement_servo.py`、`visual_servo/workflow/grasp_only.py` 中的 `align()`：比较两种控制方法。
6. `common/kinematics/`、`common/motion/` 与 `common/hardware/`：核对运动预检、实际命令及反馈检查。
7. `visual_servo/workflow/placement_demo.py`、`common/recording/`：确认结束行为与证据保存。
8. `visual_servo/workflow/runner.py`：单独理解完整任务框架，避免与两条独立入口混淆。
