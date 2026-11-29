# V4运动：转移/XY伺服用EAIK＋MoveJ，竖直抓放用MoveL

XY伺服、粗接近及转移共用 `transport/eaik_servo.py`，固定使用EAIK 1.2.2。
按操作者最新选择，抓取下降/抬升、放置插入、松爪后抬升、闭爪按压和退出均使用单次MoveL；其余运动使用EAIK＋MoveJ。
GUI、`run_observation2_cycle.py`、独立抓取及放置伺服均使用该后端。
2026-10-24：跟踪高位、末段MoveJ接近与重建回退/恢复前进统一为20%，
读取 `grasp_only.yaml` 的 `high_speed_percent` / `approach_speed_percent` / `return_speed_percent`。
GUI观察/运输速度与循环命令行 `--speed-percent` 不再覆盖跟踪接近速度。
正常运行命令不变；开始运动前先检查EAIK依赖及Piper-X模型分解是否可用。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python -m pip install 'EAIK==1.2.2'
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_cycle_gui.py --physical --tapir-input-size 320
```

实际流程：等待停稳 → 获取新图和实际配对位姿 → 检测目标中心/放置下边界 → PD计算XY →
EAIK求法兰目标的全部候选解 → 过滤近似解、越限解 → 选离当前实际关节角最近的合法解 →
检查SDK正解残差和MoveJ插值路径 → 一次非阻塞MoveJ → 下一轮停稳测量。
PD增益、示教参考、两阶段夹爪对准、实际运动响应处理保持原逻辑。
不使用普通 `move_joint()` 的0.005rad到位容差判断每一步成功；仍根据实际运动和新图闭环。

放置伺服使用二维误差距离 `sqrt(du²+dv²)≤1.0 px` 验收。进入原接近目标范围
（两轴误差绝对值均≤6px）时，PD修正和回退最大XY步长均为1mm。
首次误差达标后停止发送运动命令，连续采集3帧新图；时间戳和相机帧号须推进，
三帧误差均不超过1.0 px，且检测中心最大两两距离≤1px，才报告对准。
误差达标但中心不稳定时保持静止继续复测；误差超限则重新进行PD，之后重新累计确认帧。
保存放置位前会再次复核最终3帧证据，精度或稳定性不通过时不保存。
`servo_report.json.confirmation` 和 `aligned_pose.json.alignment_confirmation` 保存确认结果。
这些配置位于 `config/slot_approach.yaml` 的 `servo`，抓取两阶段验收沿用抓取配置。

模型来源是正在使用的SDK `get_mdh("piper_x")`。SDK为**改进DH**，不能直接传给接受标准DH的
`DhRobot`，而是构造含关节零位偏移的零位关节变换，传给 `HomogeneousRobot`。
运行时分类应为 `6R-THREE_INNER_PARALLEL`。所有目标仍是基坐标系下的法兰位姿，
没有再次叠加113mm物理工具偏移。

目标Z和姿态沿用原伺服锚点。XY伺服仍检查关节插值的中点及采样点，
其相对笛卡尔插值参考的偏离使用现有机械臂位置/姿态容差，小步关节变化沿用原0.35rad上限；
这些点仅用于校验，不作为运动指令发送。
无合法精确解、模型不一致或路径检查失败时停止并记录，不转入TRF等其他IK。
通用运输规划器也使用EAIK，不再使用TRF。每个动作阶段只求解最终目标并发送一次运动命令；
已删除自动拆分、小步下降循环及中间点执行，不再要求长距离MoveJ贴合笛卡尔参考直线。
抬升、转移、下降、插入、闭爪按压等原有流程阶段顺序保留；每个阶段内部不插点。
不声称MoveJ轨迹严格为直线。指定的竖直抓放、抬升和按压发送SDK MoveL，不发送MoveP。
TAPIR回退后的恢复会重新对当前阶段终点求EAIK解；观察位和稳定帧已有保存关节角，直接MoveJ。
粗位置处若触发跟踪恢复，连续清晰帧确认完成后继续保持机械臂静止；首次新管口结果的发布
使用 `grasp.capture_timeout_s` 的交接预算（当前10秒），不应用250ms跟踪发布年龄限制。
发布并确认实测管口结果后，才在同一个视觉线程上停用TAPIR，进入逐帧管口检测的XY伺服。
预测点和请求之前的图像不能完成交接；接近阶段250ms保护、超时、检测错误和取消检查保留。
运动指纹包含 `ik_backend: eaik` / `motion_backend: movej` / `movej_execution: endpoint` /
`vertical_descent_backend: movel`，旧缓存不能自动复用。
仅GUI演示/仿真后端使用其自身仿射模型的精确反解，不表示真实Piper运动结果。

每一步的 `ik_motion` 保存到原有 `servo_report.json`：

- 放置：`destination/servo/servo_report.json` 的 `steps[].ik_motion`。
- 抓取：本次attempt的 `servo_report.json` 的 `history[].ik_motion`。

包含EAIK版本、实际MDH、构型类别、候选数、目标关节角、FK残差、采样路径偏差、IK与准备耗时。
日志会显示 `[motion] EAIK+MoveJ ... grasp/place vertical descent, lift and press=MoveL`、
`[grasp-xy]` 或 `[placement-xy]`。

当前MoveL默认均为10%：抓取下降/抬升在 `config/grasp_only.yaml` 的
`grasp.descent_speed_percent` / `grasp.lift_speed_percent`；放置下降/抬升在
`config/observation2_cycle.yaml` 的 `placement_descent_speed_percent` / `placement_lift_speed_percent`；
松爪后抬升、按压、退出共用 `post_place_press.speed_percent`。
GUI同一速度行新增“抓放 / 抬升 / 按压 MoveL %”，默认10%，统一覆盖上述MoveL速度；
两个XY伺服默认各20%，运输速度独立。MoveL选择值随偏好保存，任务开始后不可修改。
2026-10-23之前的速度偏好首次重启时采用新MoveL/伺服默认值，之后保存的新选择继续恢复。
命令行仍使用各自配置，也可单独指定下降速度
`--grasp-descent-speed-percent 10 --placement-descent-speed-percent 10`。
MoveJ和MoveL的速度百分比含义不同，不能据百分比直接推算相同的末端mm/s；删去分段后的运动也不再包含中间到位等待。

抓取下降及放置插入的目标固定roll=π、pitch=0，保留对准时的yaw和XY，不再复制反馈中的微小roll/pitch偏差。
进入MoveL前检查起始姿态已竖直；运动中每轮TCP反馈检查工具轴倾角，超过现有
`motion_orientation_tolerance_rad: 0.02`（约1.15°）则发送当前关节保持并报错，不继续夹持或释放。
夹取后先保持XY/yaw竖直上升50mm（`grasp.lift_m: 0.050`），到位后才返回观察位1并转移；
该目标在夹爪闭合前与下降目标一起完成IK预检查。
带管离开观察位1时，不再原地降到250mm：直接以一次EAIK＋MoveJ到保存放置位的XY/yaw、
竖直姿态和法兰Z=0.250m，确认到位后才以10% MoveL下降至放置高度。
上方高度位于 `config/observation2_cycle.yaml: placement_above_flange_z_m`；两个终点在首次运动前一起预检查，
不调用空夹爪的三段接近规划，不插入中间执行点。MoveJ扫掠轨迹仍未经过带管碰撞验证。
完整周期最开始的空夹爪盒2准备独立使用一次EAIK＋MoveJ，从观察位1直接到目标粗位置
（当前法兰Z=0.193m），不再先降到/经过250mm过渡目标；到位、开爪后视觉伺服并保存放置位。
这一修改仅作用于GUI/两观察位完整周期的首次准备，不改变后续带管放置和独立示教接近路线。
放置后松爪、抬升30mm、闭爪、下压到法兰Z=0.190m、抬升退出、继续升到转移高度，均使用MoveL。
这里的保证是控制器直线姿态约束和反馈容差内验收，不表示真实机械臂具有零误差。

离线检查保存帧，不打开相机、CAN或GPU：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/diagnostics/check_eaik_xy.py \
  --frame /绝对路径/某次运行/destination/servo/step_009/current/frame.json
```

检查结果单独写入 `output/tests/eaik_xy_servo/<时间>/report.json`。计算残差和耗时是离线模型结果，
不代表实机执行精度，也不表示已验证小步运动死区。

追加 `--all-stages` 会同时检查接近、下降、抬升和按压的单次运动终点解，并标出MoveJ/MoveL，结果写入
`output/tests/eaik_all_movej/<时间>/report.json`；仍不连接硬件。

算法与接口来源：[EAIK作者项目](https://github.com/OstermD/EAIK)，
Ostermeier、Külz、Althoff，*Automatic Geometric Decomposition for Analytical Inverse Kinematics*，2025。
