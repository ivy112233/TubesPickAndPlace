# D435 图像伺服独立标定

## 新增抓取模式（2026-10-21）

统一入口 `teach_placement_parallax.py` 支持 `--mode placement|grasp`，默认placement，下面原放置步骤保持。抓取模式示例：

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/calibration/teach_placement_parallax.py K10 --mode grasp --step-mm 0.5
```

此命令会实际移动机械臂：到保存的抓取观察位2、左ID4四角PnP、预检后到竖直193mm/13mm粗位，再打开同一个GUI手动XY微调。D/A/W/S、步长控件、冻结/重新取景/确认保存一致；抓取模式不执行放置装配、O开爪、Z下降步骤。冻结后点击目标管口中心附近，保存RANSAC实测中心对应的抓取视差，复用原放置夹爪中心。参数和完整目录见 [grasp_teaching.md](../../docs/grasp_teaching.md)。抓取标定位于独立 `data/calibration/image_servo/grasp_parallax/`；原 `placement_parallax/` 不变。


第一项只采集腕部 D435，不连接 CAN；第二项会连接 Piper X / v189 / can0，实际移动到目标槽并支持键盘 XY 示教。相机序列号 `801212071416`，原始彩色 `640×480@30 Hz`。两项与 V4 实机运行共享设备互斥锁，不同时运行；关闭其他占用相机或控制机械臂的程序。

## 1. 点选夹爪中心

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/calibration/record_gripper_center.py
```

窗口显示原始实时图像。使夹爪保持后续伺服使用的姿态和开度，在画面中点击你定义的夹持中心。左键点击即冻结当前显示帧并标记绿色十字；冻结后可以再次点击修正。图像不缩放，坐标原点为左上角，u 向右、v 向下，单位为原图像素。

下方条件默认来自 `config/slot_approach.yaml`：法兰 Z=0.193 m、RPY=`[π,0,-π/2]` rad、开度=0.040 m。这些是预填值，不是机器人反馈。如果实际使用不同条件，请如实修改。填写适用槽口平面说明，核对后勾选确认，按 Enter 或“保存”。终端打印标定 JSON 和本次证据目录，窗口提示保存成功。

- 空格/按钮：冻结或继续；继续会清除旧选择及确认。
- 左键：选择或修改冻结帧中的点。
- R/“重新取景”：恢复实时画面，清除点及确认。
- Enter/“保存”：保存当前冻结帧和标定；未选点或未确认不会保存。
- Q/Esc/关闭窗口：退出并释放相机；不保存未提交选择。

字母/空格快捷键在文本输入框中不生效，避免干扰填写；可点击图像后使用。

## 2. 人工放置、210mm对准、开爪后下降点选（2026-10-19）

**此命令会使能并实际移动Piper X/v189（can0）。** 保持工作区清空并核对急停，关闭其他相机/CAN占用程序。目标必须是盒2当前空槽，观察时仍要求ID4＋ID3同帧有效。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/calibration/teach_placement_parallax.py F3
```

把 `F3` 换成目标槽号。顺序如下：

1. 以10%速度到保存观察位，采图并做双码定位、占用检查。
2. 开爪到15mm，等待人工放置/装配夹爪；准备好后在**启动终端按Enter**。等待期间持续检查反馈和观察位，终端Ctrl+C可取消。
3. 闭合到7mm并验证，再沿完整预检路径接近指定粗位置：**法兰Z=0.210m**、RPY=`[π,0,-π/2]`，开度保持7mm。路径先经0.250m运输高度。
4. 示教窗口出现后，**D/A调整基座±X，W/S调整基座±Y**；保持Z=0.210m、RPY和7mm开度。默认每步0.5mm、速度3%，30mm半径内调整；长按不连发，忙碌按键不排队。
5. 人工对准后按 **O**（字母O），等待停稳，再张开到 **30mm**。此后锁定XY调整。
6. 按 **Z**，保持当前XY和锁定RPY，以3%速度竖直下降到**视觉伺服高度0.193m**。到位后滚动等待静止图像/反馈配对并自动冻结。
7. 在冻结图上点击指定槽的**下边界中点**，勾选确认，再在**示教窗口按Enter**保存。第一次点击即选择，不再触发一次下降。

| 按键 | 行为 |
| --- | --- |
| D / A、W / S | 仅在210mm对准阶段进行XY单步调整 |
| O | 对准后停稳、开爪30mm，结束XY调整 |
| Z | 仅在开爪成功后下降到193mm，并冻结静止配对图 |
| 空格 / R | 仅在下降完成后重新采图/恢复取景，清除旧点和确认 |
| Enter | 窗口内：点选并确认后保存；初始装配阶段：在终端确认装配 |
| Q / Esc / 关窗 | 取消并等待当前操作退出、健康反馈下保持位置，再释放设备 |

开爪前不能下降，下降完成前不能点击或保存；开爪后及下降后均禁止再按XY键运动。R恢复取景也不会重新允许XY调整；需重做210mm对准时退出并重新运行。下降/开爪/到位/反馈检查失败都会停止，不使用运动中的图片或错误高度生成示教。窗口中不设置任意Z或旋转点动键。

独立配置 `config/placement_teaching.yaml`：粗接近 `target_flange_z_m: 0.210`、`gripper_width_m: 0.007`；`manual_assembly` 配置15mm装配开度、30mm点选开度、193mm点选高度、3%下降速度及10秒静止采样预算。总预算仍为1200秒，包含人工等待。此入口不调用自动PD伺服。

最终点选条件为**193mm＋30mm**。已有夹爪中心仍保留原始高度/开度：当前12mm中心在 `reuse_center_at_changed_width: true` 下可沿用到30mm，仅允许开度迁移，不能迁移高度、RPY或平面。界面显示本次最终条件，终端及报告记录迁移未验证；新视差JSON保存真实的193mm/30mm条件、原始中心条件、`center_width_transfer_unverified: true`和中心文件哈希。假设是对称开合不改变固定夹持轴，尚需实物核对。也可先在193mm/30mm真实条件下重做中心标定，再关闭该选项要求严格匹配。

可选 `--center /绝对路径/中心标定.json --step-mm 2`，步长允许0.1～5mm。相机从观察到保存始终由该流程独占；开爪、下降和静止采集时暂停UI采集，避免同时读取同一相机。

保存量定义：

```text
gripper_center_uv                  = [u_g, v_g]
aligned_target_feature_uv          = [u_a, v_a]
target_minus_gripper_offset_uv     = [u_a-u_g, v_a-v_g]
desired_target_feature_uv          = [u_a, v_a]
后续伺服像素误差                    = 当前检测到的下边界中点 - desired_target_feature_uv
```

例如夹爪中心 `[340,310]`，实际对准时槽下边界中点 `[330,350]`，记录偏移 `[-10,+40]`；后续让检测中点趋近 `[330,350]`。偏移包含高度视差及目标特征到夹持轴的几何偏移，不是单独测得的纯光学视差。更换目标平面高度、工具姿态、开度、相机安装或成像模式需重新标定。保存前重新检查实际位姿与冻结配对记录一致。

正常结束、失败或 Ctrl+C 均释放相机/CAN，健康且反馈新鲜时请求当前位置保持；不自动回零、失能或发送复位。运动中关闭窗口会先请求取消并等待工作线程退出，再释放设备。路径检查不含环境碰撞认证。实际对准由操作者确认，图像点击不构成自动成功判断。新流程额外保存 `teaching_stages.json`，记录210mm开30mm、下降至193mm各阶段的实际法兰、关节和开度；最终标定引用该阶段文件及哈希。

## 文件位置与版本

- 入口脚本：`scripts/calibration/`；中心标定/图像保存：`interface/pixel_calibration.py`；独立示教：`interface/placement_teaching.py`、`workflow/placement_teaching.py`（均位于 `src/wrist_tube_sorter/`）。
- 标定输入：`data/calibration/image_servo/gripper_center/<时间>_gripper_center.json`、`placement_parallax/<时间>_box2_F3_placement_parallax.json`。
- 最近保存版本指针：`data/calibration/image_servo/gripper_center_latest.json`、`placement_parallax_latest.json`。只有点击保存才更新，历史版本保留。
- 每次保存的证据：`output/runs/calibration/<北京时间>_<标定类型>/`，含 `wrist_original.png`、`overlay.png`、`camera_intrinsics.json`、`calibration.json`。
- 整个示教运行：`output/runs/calibration/<时间>_box2_F3_placement_teaching/`，含观察原图、双码位姿、占用/定位、完整路径、`xy_steps.json`、`aligned_frames/` 静止图像/反馈配对及 `run_report.json`。标定版本固定引用此槽号、对应冻结帧、锁定姿态与路径来源。
- 测试证据：`output/tests/pytest/20261017_placement_teaching/`（V4 全量 284 passed、2 skipped）。

标定 JSON 保存图片/内参 SHA256、相机签名、源帧号/时间戳、人工声明的适用条件；视差记录还固定引用所使用的夹爪中心版本及其哈希。最新指针只是便捷入口，后续任务应固定记录实际使用的版本。保存后更新视差latest指针；主程序后续启动会读取新视差。主程序仍是193mm/40mm伺服，会沿用其显式开度迁移配置。

示教锁定检查与粗接近到位验收共用 `run_profile.yaml` 的运动位置/姿态门限，目标 Z/RPY 仍为名义配置值，不重新锁到偏差后的到位位置。越限写入运行目录 `lock_violation.json`，包含实际位姿、目标、分项误差、门限与触发项。

## 运行中切换 XY 步长

默认0.5mm。窗口底部“XY 单步 (mm)”可输入0.1～5，点击“应用步长”，以旁边“当前 … mm”为准。输入但不应用不会改变步长。修改本身不移动，下一次 D/A/W/S 才按新步长移动；运动或配对采集中不能修改。每一步实际使用的步长记录在 `xy_steps.json` 的 `step_m` 字段。

可直接从2mm启动：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/calibration/teach_placement_parallax.py H2 --step-mm 2
```

微调指令发送后立即返回，不等待达到目标或停稳，也不做逐步到位超时判定。日志记录 `command_sent=true`、`arrival_verified=false`，仅表示已发送。下一步从当时实际反馈 XY 加上所选步长生成，未完成的偏移不累计；新指令可替换上一目标。固定Z/RPY、反馈、路径及30mm总范围检查保留。

### 微调发送方式（2026-10-17 更新）

键盘 XY 微调仅做发送前的路径/限位和反馈检查，再以3%速度发送线性目标，不调用等待到位函数。可以观察图像后多次按键调整。界面提示“指令已发送（不等待到位）”，不宣称已完成位移。粗接近仍验证到位；O开爪和Z下降均检查阶段，Z下降后自动采静止配对图，点击保存仍检查位姿未变。请在图像中确认实际对准并停稳后再冻结保存。

2026-10-19验证：新旧示教及图像标定专项58项通过，V4全量456项通过；当前12mm中心与新最终193mm/30mm条件的显式迁移预检通过。本次未连接/移动Piper X/v189或can0，相机/CAN均仅使用模拟接口。
