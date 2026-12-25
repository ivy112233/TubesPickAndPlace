# 放置后固定按压（当前GUI及两观察位流程）

[视觉伺服操作指南](../START_HERE.md#视觉伺服) · [双观察位流程](observation2_cycle.md)

本页描述视觉伺服放置后的动作。Grid02 的释放和按压逻辑见 [PPO 流程](../ppo/README.md#图形界面)。

当前默认不进行侧面观察，每次放置松爪后执行一次闭爪按压。
顺序为：记录位放置并松爪 → 抬升30mm → 闭合夹爪 → 沿用放置XY和RPY，
EAIK＋MoveJ下降至基坐标系法兰Z=0.190m → 停留0.3秒 → 抬升 → 返回观察位1复核占用。
这里的0.190m是法兰Z，不是夹爪接触面或试管顶部高度。整个过程中不旋转到水平姿态。

GUI的“放置后按压一次（默认）”初始勾选，可取消；命令行完整抓放默认也执行。
仅对准模式不会放置或按压。参数位于 `config/observation2_cycle.yaml: post_place_press`：

```yaml
post_place_press:
  enabled: true
  flange_z_m: 0.190
  lift_m: 0.030
  speed_percent: 5
  hold_s: 0.3
```

抬升、按压和退出均用独立5%的MoveL速度，不沿用任务转移速度。
所有按压路径在第一次抬升前统一预检查IK；抬升到位后才闭爪。
下降和抬升先通过EAIK目标可达性检查，再以MoveL执行，沿用现有机械臂2mm到位容差和反馈检查。
抬升、按压、退出各发送一次到终点的MoveL，不插入中间点，保持竖直姿态并监测倾角。
随后升到转移高度的动作也用MoveL，默认5%。
取消、到位失败或硬件故障时中止，由主流程保持当前位置，不自动重复按压。
这是位置控制动作，不具备轴向接触力闭环；执行完成不代表已测量确认试管完全落座。

每个episode的attempt中新增 `placement_press/plan.json` 和 `placement_press/result.json`，
记录放置位、完整路径、按压意图、实际反馈和执行结果；不需要D415或额外按压标定文件。
历史 `side_press/` 记录和标定模板保留，不参与当前GUI和两观察位抓放流程。

## 历史D415方案（当前不调用）

以下为保留的历史侧面判高方案及标定格式，不是当前GUI按压的前置条件。

请将 `config/examples/side_press.template.json` 复制到
`data/calibration/pressing/side_press.json`，填写实测量后再将 `operator_verified` 设置为true。
不要用示例数值代替实测数据，也不要改写已有手眼/示教参考。

- `camera_serial`：固定侧面D415序列号（当前211622069098）。
- `T_base_side_camera`：D415彩色光学系到机械臂基座的4×4变换，米。
- `horizontal_flange_rpy_rad`：已验证可达的水平夹爪法兰姿态，弧度，RzRyRx。
- `contact_offset_flange_m`：法兰到闭合夹爪实际按压接触面的偏移，法兰坐标系，米。
- `height_threshold_m`：相对正常落座参考的判高阈值，必须结合D415深度噪声测定。
- `maximum_depth_spread_m`：目标ROI有效红色深度点的基座Z值95%～5%允许跨度，米。
- `clearance_m`：旋转为水平姿态和横向移动前接触面到目标上方的净空，米。
- `precontact_gap_m`：开始接触前的净空，米。
- `slots`：每个目标槽位在固定D415画面的独立ROI `[x0,y0,x1,y1]` 和正常落座顶部
  `seated_top_z_m`。ROI应只覆盖本槽管口，不能混入相邻槽位或大面积侧壁。

建议先保存正常落座/人为高出/无管三种D415样本，验证目标ROI、深度有效率和高度分布。
透明/反光试管可能导致深度不可用；无有效深度、样本不一致都报告unknown，不触发按压。
仅靠固定相机RGB像素，无法直接将“高出几像素”当作基座毫米高度。

启用后的顺序：放置松爪 → 抬升 → 观察位1及占用复核 → D415连续3帧判高 →
预检查全部按压路径 → 安全高度闭爪 → 保持目标接触XY、水平姿态下移按压一次 →
抬升 → 观察位1 → D415再次复核。全部按压路径用IK先检查，真实接触段分步下降。
接触XY沿用保存放置位的XY，并用实测水平接触面偏移补偿法兰坐标。
单次按压行程受 `config/run_profile.yaml: pressing.max_travel_m` 限制（当前3mm），
超出范围只报告需人工检查；没有接触力传感反馈，不声称验证了接触力或机械成功。

所有D415原始RGB、对齐深度、相机内参、标定快照、判高结果和按压计划均写入
本次episode尝试目录的 `side_press/`，不覆盖旧记录。
