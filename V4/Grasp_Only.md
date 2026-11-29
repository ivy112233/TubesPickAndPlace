# 单支源管抓取：V4流程，仅替换跟踪

## 当前范围：只迁入V1.6跟踪

最新开爪顺序：观察位仍保持原0mm开度，完成双码/左码PnP、占用及粗路径规划后，执行 `open_gripper_after_pnp`，张开至 `approach.gripper_width_m`（默认30mm）并验证实际开度/原法兰位置；随后重新配对停稳RGB和实际反馈、投影原目标，才初始化跟踪。MoveJ/MoveL接近期间保持30mm，不再闭爪初始化。仅跟踪模式同样以30mm开始，最终仍按 `--final-gripper-width-mm`（默认40mm）设置开度。原PnP、粗目标、检测和PD伺服参数不改；后续13mm精对准仍按原伺服流程执行。跟踪初始化图改存 `vision/tracking_seed_open/`，报告标明 `initialized_after_open=true`。

之前整段V1.6抓取迁移已从默认入口撤回。`run_grasp.py`恢复原V4观察、占用、双码/左码PnP分工、粗目标规划、口沿检测、PD伺服、下降闭爪抬升；只在开始跟踪处接入 `grasp/v16_tracking.py`。V1.6原始文件及V4放置相关代码/配置均不改。

不变项：观察位读取 `config/run_profile.yaml.survey_seed`，观察开度0mm；两盒HSV占用保持原设置；粗XY仍由左ID4 PnP和原工具补偿计算，顶部跟踪种子仍由ID4＋ID3联合PnP投影；MoveJ到225mm、MoveL到195mm的目标、路径和速度保持；到位后原浅色口沿RANSAC检测与原PD两阶段对准保持，目标像素 `[339,336]`、30/13mm开度、3/3px门限和所有增益、步长、行程预算保持。完整抓取依旧下降16mm、7mm目标闭爪和30mm抬升；未引入V1.6的接触effort或高位抬升流程。

新的跟踪适配器调用V1.6原 `_LiveIdentityTracker`（架体/LK光流＋局部口沿融合）。输入仅为V4已经生成的源盒100点投影和原初始化图/中心；不运行另一套观察检测、不读V1.6观察位或四角示教。原相机由V4持有，原视觉线程向跟踪器逐帧提供RGB，初始化/预热/更新保持同一线程；继续受V4的0.25秒新鲜度门限约束。跟踪期间的融合检测仅修正跟踪先验，不替代伺服的实测中心；到位后仍必须由原V4 `RimCenter`独立检测并交接，再调用完全未变的 `align`/PD算法。

跟踪专用配置 `config/grasp_tracking_v16.yaml` 只含跟踪及其局部融合参数；原 `config/grasp_only.yaml` 和放置配置不改。TAPIR专用0/40mm切档和AMS重新初始化不适用于此光流跟踪器，当前不触发这类恢复运动；PnP和粗路径规划完成后先张开30mm并验证，再采停稳新图初始化跟踪，接近途中保持30mm，粗位置继续核对开度。跟踪失效、陈旧图像或取消时由原V4保持并清理。到位前调用原V1.6跟踪身份确认，失败不能进入伺服。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
# 原V4观察/粗定位 → V1.6跟踪 → 原V4视觉伺服，到精对准后结束
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py H5 --execute --align-only
# 相同前序流程，对准后执行原V4下降抓取抬升
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py H5 --execute
```

实机命令会操作Piper X/v189、can0及绑定序列号D435，运行前核对工作区和急停。原 `--speed-percent`（默认接近各5%）、`--settings`、Tk实时窗口、Q/Esc/关闭窗口停止、`--no-preview`及设备互斥均保留。`--v16-config`不再提供。正常结束先等任务退出并释放相机/CAN，再启动其他控制程序。

`--tracking-only`仅跟踪到原V4粗位置并设置最终指定开度，仍支持 `--final-gripper-width-mm`；`--observe-only`仍执行V4观察/占用/原口沿检查，不加载新跟踪；`--project-only`仍按原V4投影流程运行，不加载跟踪；图像/观察回放保持原V4用途。

输出仍位于 `output/runs/grasp_only/`，报告记录 `tracking_backend=v1_6_optical_flow`；逐帧来源为 `v1_6_tracking_prediction`，不作为伺服实测。原 `rim_handoff`、`vision/coarse_mouth/`、`servo_report.json`和最终保持/清理证据保留。此前整段迁移的 `grasp_v16.yaml`/`workflow.grasp_v16`及原版算法测试仅留作历史副本，不由当前CLI调用。

验证：完整离线套件 **894 passed、3条既有ONNX/Torch警告、无跳过**。65个原配置/观察/标定/硬件/伺服文件哈希及8个关键函数/类校验一致；测试覆盖同一V4观察/粗规划路径、跟踪交接、原PD伺服与失败保持。保存的V4原图仅用于静态及已知小位移重放，不能代替真实接近过程验证。未操作相机/CAN/机械臂。日志 `/tmp/v4_tracking_only_correction_full_20261020.txt`。

## 早期实验记录（历史）

以下TAPIR/AMS跟踪和整合记录仅用于回顾当时实验；其中跟踪方式、恢复策略及命令行为以本页当前范围为准。观察、几何粗定位和PD伺服描述仍按对应V4原配置执行。

## 迁移前V4整合及调试记录

以下是此前V4 TAPIR/AMS抓取实验的归档说明。涉及默认完整抓取、观察位、粗定位、伺服算法及其参数的描述均属于迁移前版本；当前默认流程以上节为准，`--tracking-only`与`--project-only`的独立调试说明仍适用。

独立入口是 `scripts/run_grasp.py`，配置是 `config/grasp_only.yaml`。不用U-Net、ONNX管口中心模型、目标槽记录或放置/按压流程。V1.6保持原样；V4原来的 `run_slot_approach.py` 仍执行原放置对准/人工装配流程。

## 跟踪＋到位中心检测＋抓取视觉伺服（2026-10-20）

默认完整抓取及 `--align-only` 已复用此前 `--tracking-only` 的接近流程：双码顶部投影建立17点查询 → 0/40mm夹爪切档、遮挡优先恢复及低点数AMS重新初始化 → 到法兰Z=195mm粗位置 → 保持并设置/验证30mm开度 → 核对实际到位 → **开始检测目标试管口沿中心** → 30mm预对准、13mm精对准。完整抓取随后下降16mm、以7mm目标开度闭爪、抬升30mm并保持；`--align-only` 在精对准后结束。

正常接近不要求观察位或途中的口沿中心检测成功；低点数恢复仍按原流程运行AMS。粗位置后的伺服中心使用现有浅色口沿RANSAC检测器，TAPIR中心和尺度只提供目标ROI先验。交接沿用同一个视觉线程和TAPIR因果状态，不重新初始化查询或打开第二个相机。程序等待交接请求之后采集的 `pale_rim_ransac` 实测结果；预测中心不能通过交接。之后停用切档/回退/AMS恢复，13mm精对准期间不会被跟踪恢复改回40mm。检测失败、超时、陈旧图像、反馈故障或取消均保持退出，不进入下降抓取。

在V4目录执行，槽号替换为盒1实际有管位置（以下命令会操作硬件）：

```bash
# 跟踪接近＋中心检测＋两阶段视觉伺服，到精对准后结束
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K7 --execute --align-only

# 跟踪接近＋视觉伺服＋下降抓取抬升
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K7 --execute
```

默认接近速度仍为5%，可用 `--speed-percent` 覆盖；`--tracking-only` 仍到最终指定开度后保持结束，不进入伺服。`--final-gripper-width-mm` 仍只用于该调试模式；完整抓取的交接开度读取 `approach.gripper_width_m`，默认30mm，不使用跟踪调试的40mm终点。`--observe-only` 和 `--project-only` 保留各自独立行为。

终端阶段为 `coarse_approach_with_tracking` → `set_final_gripper_width` → `verify_coarse_arrival` → `acquire_measured_mouth_after_coarse_arrival` → `rim_xy_alignment`。报告新增 `rim_handoff`，记录首份实测中心、帧号、时间、来源、开度及标记图；原图和检测证据保存到 `vision/coarse_mouth/`。伺服仍输出 `servo_report.json`。像素参考 `[339,336]` 沿用旧源盒参考，状态仍为当前安装下未验证；本次代码整合不构成实机标定或抓取成功验证。

离线验证：在V4目录运行 `env -u PYTHONPATH ../.venv-tapir/bin/python -m pytest test -q`，结果 **664 passed、3条既有ONNX/Torch警告、无跳过**。专项140项覆盖正常交接、同线程/尺度延续、真实合成口沿检测与预测区别、交接失败/陈旧/取消阻止抓取、恢复停用及资源清理。全量日志 `/tmp/v4_tracking_grasp_integration_20261020.txt`；全部使用离线/模拟接口，未连接相机或CAN、未操作硬件。

下方较早的启动/接近实验记录中，“从观察位持续口沿检测”和“其他模式不变”描述属于整合前行为；当前默认流程以本节及执行顺序为准。


## 遮挡先切档，再按低点数启动AMS恢复（2026-10-20更新）

AMS恢复的候选中心允许偏移已调整为 `0.5 × 当前估计槽距`（此前为0.4），用于与本帧TAPIR提示中心比较。H5失败帧对应门限由15.22px变为19.02px；独立的抓取RANSAC检测器仍使用其原有配置。

适用于 `run_grasp.py` 完整抓取、`--align-only` 和 `--tracking-only` 的跟踪接近阶段：**遮挡恢复优先**：无论可见点数多少，当前帧检测到遮挡时先按原2帧确认，保持停稳、切换夹爪档位、返回最后有效无遮挡位姿并恢复TAPIR快照；确认阶段若仍可见点≤8，则转入AMS检测及重新初始化。未检测到遮挡但可见点≤8时直接进入AMS恢复；最终开度确认期间的低点数仍可进入AMS。低点数触发帧先保存原图、TAPIR查询点/置信度/尺度及时间配对的实际关节反馈，再由运动所有者保持停稳，一次MoveJ回到该触发帧实际关节位姿并核对反馈；此分支不改变夹爪宽度。这里的“最后一帧”指触发低点数的最新一帧，并非更早的无遮挡检查点。

回到位姿后，原视觉线程取得新帧，用已有TAPIR状态计算本帧提示位置；多点中心拟合失败时用本帧可见查询点中位数，无可见点时使用本帧全部查询点中位数。沿用最近有效尺度建立ROI，运行此前紫色的**完整浅色边缘轮廓＋AMS椭圆拟合**（轮廓支持≥65%、弧段≥200°、尺寸/中心偏移/红色口沿支持检查）。检测得到的中心重新建立17个TAPIR查询点与因果状态，同时重置尺度基准。初始化帧只作为种子，不算新鲜跟踪确认；其后须连续3帧可见点>8、有至少6个一致内点且无遮挡，才重发原运动目标。失败、超时、反馈不配对或检测无候选均保持退出。检测通过和置信度恢复尚不能独立证明目标身份。

阈值在 `config/grasp_only.yaml` 的 `tracking_jaw_switch.reseed_visible_points`，默认8（允许1～16）；`maximum_reseeds` 默认6。原最终指定开度仍在粗位置执行。命令不变：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K7 --execute --tracking-only --speed-percent 20 --final-gripper-width-mm 40
```

证据在本次运行的 `tracking_recovery/reseed_001_detection/`（trigger.png、held.png、overlay.png、detection.json）及 `reseed_001/`（重新初始化的完整TAPIR状态/种子图/配对反馈）。检测图中紫色椭圆是AMS结果，绿色中心用于重初始化，黄色提示来自TAPIR，青色框为检测ROI。所有初始化、推理、状态复制和恢复由同一视觉线程执行；控制线程负责机械臂，CPU写盘线程仅接收拷贝后的证据。

本次遮挡优先级修正专项126项、全量651项通过（3条既有ONNX警告），日志 `/tmp/v4_occlusion_priority_full_20261020.txt`。测试覆盖同帧低点数/遮挡优先切档、切档返回后再AMS、确认通过后才恢复原运动；本次201933运行的触发记录为5个可见点和12个遮挡点，会进入切档分支。共享检测器复测全部181张已有原图，与之前紫色方法的接受/拒绝及中心坐标完全一致；使用K7原274帧状态处理276帧剩5点，执行新恢复路径检测中心 `(349.881,252.575)`，重初始化后连续三次17点。报告：`output/tests/grasp_only/ams_recovery_20261020_201241_581305/result.json`。此回放的停稳反馈为模拟，后续图像是同一保存帧的重复输入，不能代替实机新帧验证。本次未连接相机或CAN、未操作硬件。此前“未启用自动椭圆重置”的记录属于历史，以本节为准。


## 第二种方法：粗接近后按实际法兰反馈投影Z=15mm试管顶部中心

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py G5 --execute --project-only --speed-percent 20
```

`--project-only`是独立阶段模式，与 `--align-only`、`--tracking-only`、`--observe-only`互斥。流程为：原观察位采集 → 原双码PnP/两盒HSV占用 → **左侧ID4单码PnP**计算架体相对基座位姿和盒1目标粗XY → 规划/执行MoveJ到目标上方30mm、开30mm、MoveL到法兰Z=0.195m → 核对到位 → 等待停稳，重新采集D435原图及配对的实际法兰位姿 → 投影指定目标在架体系Z=15mm的试管顶部中心。目标粗位置和最终管口投影共享同一份左码架体位姿，只用ID4的四个角点求解，不混入右码角点或双码PnP矩阵。TAPIR和口沿/RANSAC检测均不初始化或运行，不执行XY伺服和抓取。

本模式粗接近姿态与当前放置相同，直接读取 `slot_approach.yaml.target_flange_rpy_rad`，当前为 `[π, 0, -π/2]`（角度 `[180°, 0°, -90°]`），工具轴竖直向下。观察位仍为原观察姿态，MoveJ到高位时转成此竖直姿态，再保持姿态下降至195mm。粗XY沿用物理TCP偏移补偿后的目标：物理TCP指向槽位XY，法兰XY补偿旋转后的113mm工具偏移一次；竖直姿态下工具偏移没有水平分量，法兰XY与粗槽位XY一致。SDK工具偏移仍为零。195mm是法兰Z，不是物理TCP的Z，也不是架体系高度。其他TAPIR/椭圆抓取模式仍保留源盒示教姿态。

计算链为：`T_base_rack = T_base_flange_at_observation × T_flange_camera × T_camera_rack_at_observation`；到位后 `T_camera_rack_now = inverse(T_base_flange_measured_now × T_flange_camera) × T_base_rack`。用它变换目标 `[rack_x, rack_y, 0.015]`，再用当前相机内参和畸变投影到原始图像。当前图像不重新求PnP；使用与该图像停稳配对的完整实际XYZ/RPY，不使用指令位姿代替反馈，也不将基座系Z直接当架体系Z。

青色十字/圆圈表示架体系Z=0槽位中心的几何预测投影，顶部标明槽号、架体系Z=15mm和像素坐标；不代表实际视觉识别或精确对准。实机默认窗口在程序完成、设备释放后保留对应冻结原图，Enter/Q/Esc/关闭窗口结束查看。`--no-preview`只保存文件并在终端打印投影坐标。

新增输出：`current_view/frame.json`（到位后配对实际反馈）、`current_view/wrist_original.png`、`current_view/camera_intrinsics.json`、`mouth_projection/projection.json`、`mouth_projection/overlay.png`。图像外/相机后方会明确记录状态，不画虚假的图内中心。前提是观察后架体、基座和相机安装保持不动。`--replay-observation ... --project-only`仅检查观察和粗规划，不会生成实际到位投影。

`target_pose.json`、`source_prior.json`及最终`projection.json`记录 `source_pose_method: left_aruco`、`pose_marker_ids: [4]`和 `slot_projection_pose.json`来源。占用识别仍使用双码 `rack_pose.json`，因此观察阶段仍需两个码可见；粗位置及管口投影使用左码独立PnP结果。其他TAPIR/椭圆抓取模式保留此前左码几何来源。

## 仅TAPIR跟踪观察模式

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py G5 --execute --tracking-only --speed-percent 20
```

`--tracking-only` 与 `--align-only`/`--observe-only`互斥。观察位、两盒占用识别、目标槽位几何定位和接近运动保持；初始查询点明确使用**ID4＋ID3联合PnP的试管顶部中心投影**：架体系 `[slot_x, slot_y, 0.015]`，与双码TUBE TOP总览投影一致，不使用Z=0槽位中心。仅切换种子投影来源，粗接近XY仍沿用此前左ID4几何结果；`source_prior.json`记录双码种子来源及独立的 `coarse_pose_source`。运行时显式固定 `source_projection_z_m=0.015`，初始及后续均不调用口沿/RANSAC检测。TAPIR由同一视觉线程初始化、预热、逐帧更新，黄十字显示对应原图的跟踪预测中心、坐标、帧号及图像年龄；结果明确标为 `tapir_prediction`，不是椭圆实测中心。初始标记为 `TOP SEED / TUBE TOP seed | rack Z=15mm`，报告 `tracking_seed` 保存其像素坐标、帧号和高度；终端打印 `[tracking-seed] tube top rack_Z=15mm`。

观察位完成PnP、占用识别、TOP SEED及接近规划后，以**1档闭合0mm**初始化TAPIR并开始跟踪；不再默认预开40mm。查询图仍用停稳配对的新图和双码Z=15mm顶部投影，不重新检测占用或切换目标。新配对保存在 `tracking_seed_view/`，投影在 `tracking_seed_projection/`，查询种子图在 `vision/tracking_seed_gear_1/`。

跟踪途中有两个档位：1档闭合0mm、2档张开40mm。默认使用TAPIR原始逐点遮挡概率（与低置信度分数不同），任一点遮挡概率≥0.5连续2帧确认后，在两档间切换一次。每帧保存与原图时间配对的实际关节/法兰反馈；至少6个一致内点且所有点未被判为遮挡的有效帧更新内存中的最新快照，包含原图、17点、中心/尺度、查询特征和完整TAPIR因果状态。反馈由独立硬件监控采集，使用SDK源时间戳换算到主机单调时钟并在图像两侧插值，配对间隔上限120ms，不使用指令位姿。启动前必须已有有效快照。

确认遮挡后，冻结最后一份有效无遮挡快照 → 当前关节保持并确认停稳 → 切换并验证夹爪开度 → **一次MoveJ直接返回该帧保存的六个实际关节角** → 验证关节、法兰和新开度并确认停稳 → 同一视觉线程恢复保存的TAPIR状态 → 连续3张新鲜、有效、无遮挡且至少6个一致内点的图像通过后，重发原MoveJ/MoveL目标并恢复原接近速度。不再回放中间路点或逐点停车，不重新求逆解；返回路径由SDK规划。切档和回退期间继续显示当前D435图像，但暂停TAPIR推理，不将旧点画成新图像的测量。恢复使用原查询特征和因果状态，不根据近处投影重建17点。持续遮挡不会反复切档，必须恢复后出现下一次遮挡才再切一次。模型信号和恢复通过均不等同于已经独立证明目标身份。

MoveJ到225mm高位后保持当前档位，不发送原来的高位30mm开爪；继续MoveL到195mm低位。到粗位置后优先设置指定的**最终开度**，停止自动切档，再核对到位。默认最终40mm，示例：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py C10 --execute --tracking-only --speed-percent 20 --final-gripper-width-mm 40
```

将最后一个参数改为30即最终张开30mm；两档仍固定为0/40mm。参数范围(0,70]毫米，只用于 `--tracking-only`。配置 `grasp_only.yaml.tracking_jaw_switch` 控制遮挡阈值、点数、确认2帧、恢复3帧、状态恢复后的6秒确认预算、最多12次切换及默认最终开度。`checkpoint_max_age_s: 2`、`return_speed_percent: 20`、`return_timeout_s: 15`保持；`return_maximum_travel_rad: 0.6`现在限制当前实际关节到保存关节的最大单关节差。删除逐段参数 `return_maximum_step_rad`；返回目标检查关节限位，最终验证关节误差≤0.003rad及原法兰位姿/开度。缺少快照、反馈不配对、回退/恢复失败、图像陈旧、硬件故障或取消均停止，不重发接近目标。0.25秒图像处理时效及硬件反馈监控始终保留。

最终开度阶段先保持粗位置，取得该静止位姿的新鲜无遮挡快照，再暂停TAPIR设置最终开度、恢复快照并确认新结果；此时不回退到之前的运动位姿，也不触发自动切档。

画面底部显示当前档位/开度、遮挡点数、切换次数及 `switching/returning/restoring/confirming` 阶段。`tracking.jsonl` 的有效帧包含 `paired_feedback`、17点和遮挡概率；`run_report.json.jaw_switch.events`记录快照帧号、单个返回关节目标、`return_method: single_movej_saved_actual_joints`、返回实测结果及状态恢复事件。`tracking_recovery/anchor_<帧号>/`保存每次实际使用的无遮挡原图/标记图、`checkpoint.json`与`tapir_state.pt`；退出时另存最后一份有效快照。PT含CPU查询特征、因果状态、初始点/中心、原图尺寸和跟踪包装状态，供离线复查，不会在新进程中自动驱动机械臂恢复。每帧只在内存更新最新完整状态，避免逐帧写出约数十MB模型状态；磁盘写入在独立CPU线程完成，TAPIR初始化、推理、状态复制及恢复仍由同一视觉线程执行。

到位后仍保存 `vision/tracking_final/`并保留最终冻结画面供Enter/Q/Esc关闭。此策略仅用于 `--tracking-only`，其他模式不变。

不进入XY伺服、最终抓取下降、闭爪或抬升。保留TAPIR后端有效性、图像0.25秒时效、中心在图像内、反馈/故障和取消检查；没有帧间绝对位移跳变判定。该模式用于查看跟踪效果，跟踪预测不作为精确管口测量传给伺服。

`--replay-observation ... --tracking-only`只离线检查初始投影及接近规划，没有设备或运动序列，不能用于验证连续跟踪。

### 查询点与失效诊断

默认16个辅助查询点加1个中心查询点，共17点（编号0～16，0为中心查询点）。主图逐帧叠加全部查询点，侧面放大图显示编号，并列出每点置信度：绿/I为RANSAC内点，橙/V为可见但未选为内点（拟合未完成时也显示V），红/L为低于可见阈值；初始化时黄/S表示查询种子，尚无模型置信度。黄十字仍是最终汇总中心；0号直接查询点与多点拟合中心不一定重合，尤其center_query_alpha=0时输出不额外融合0号点。可见/内点筛选阈值保持原值。

当前TOP SEED已改为ID4＋ID3联合PnP，与两盒TUBE TOP总览使用相同解和Z=15mm平面；17个查询点围绕该双码投影生成。重合时不再重复画青色参考标记。总览槽号文字在投影十字上方，应比较十字坐标而不是文字位置。历史20261019_205538运行采用左码种子：单码(268.60,235.63)、双码(271.44,236.80)，偏差约3.07px；新种子在同一图上为(271.44,236.80)。

逐帧`tracking.jsonl`和保存帧`measurement.json`中的 `tracking.query_points` 包含各点原图坐标、置信度、可见掩码、RANSAC内点掩码和状态；初始化图中为顶层`query_points`。内点尚未计算时掩码为null，不伪造内点。跟踪失败后，`vision/failure/`保存真正失败的源图和该帧查询点，不使用上一帧成功中心冒充当前结果。`--tracking-only`失败时也保留诊断画面供Enter/Q/Esc关闭，运行报告仍为failed，不将失效中心用于运动。

## 已有跟踪图的椭圆重建查询离线试验（2026-10-20）

`python scripts/diagnostics/review_tracking_rims.py` 清点全部已有跟踪运行，处理所有现存原图（种子、途中、成功结束、失败及恢复暂停），输出原有RANSAC、完整轮廓椭圆和更严格弧段/支持率筛选的对照。`python scripts/diagnostics/replay_rim_reseed.py <summary.json>` 使用候选中心在CUDA上重建TAPIR查询，并处理后续已保存图像。两者均不连接硬件。结果见 `output/tests/tracking_rim_review/20261020_all_saved_review/report.md` 和 `index.html`。历史1270条逐帧日志中仅152条有对应原图，另含种子/终帧/快照共181张唯一图像；不能据此声称完整逐帧验证。候选拟合和可见点恢复均不能单独确认目标身份或中心准确度；当前实机未接入可见点≤8自动椭圆重置。

## 实时中心显示与取消帧间跳变判定（2026-10-19）

按当前调试要求，已删除相邻帧TAPIR中心位移超过0.4槽距时的 `tracking_identity_jump` 判定及其配置项。中心随相机运动产生较大像素位移时，仍继续在本帧预测位置附近检测口沿；口沿有效性、帧新鲜度及硬件反馈检查保留。

默认实时D435窗口逐帧显示：大绿十字/圆圈及RIM文字表示识别出的实测管口中心；黄菱形表示TAPIR预测中心；紫色为椭圆，红叉为伺服期望位置。图像顶部显示帧号、实测中心和预测中心的像素坐标，窗口下方显示图像年龄。标记绘制在对应的检测原图上，按视觉结果更新，不将旧坐标叠加到另一张新图；不传 `--no-preview` 即可查看。

## 跟踪启动修复（2026-10-19）

粗接近路径预检通过后，程序单独进入 `[grasp] tracking_startup`。TAPIR的目标初始化、静态预热、预热历史重置和后续逐帧推理均由同一个 `v4-grasp-rim` 视觉线程执行。权重/CUDA可用性的构造预检仍在分配硬件前完成；工作流线程不再调用目标 `initialize()`。

`grasp.tracking_startup_timeout_s` 默认30秒，`tracking_warmup_frames` 默认3帧。预热使用同一张初始化原图，结果不作为传感器测量、不写入正式跟踪轨迹；预热后重置因果历史，再采一张新的相机图，执行TAPIR和独立口沿检测。只有收到年龄≤0.25秒的新鲜实测中心，才挂接运行时视觉监控并进入粗接近。启动等待不放宽运行中的0.25秒时效限制。

终端依次显示 `initializing_tapir`、`warming_up_tapir`、`awaiting_first_fresh_measurement`、`ready`，随后才显示 `[grasp] coarse_approach_with_tracking`。启动超时记录 `tracking_startup_timeout`，阶段为 `tracking_startup`；报告的 `tracking_startup` 字段包含初始化/预热耗时、线程ID、首帧编号和年龄。取消和硬件反馈故障在等待期间仍会被检查；清理时为无法被Python事件立即打断的CUDA初始化预留剩余启动预算。

使用本次18:41失败运行的保存原图做离线CUDA复现：初始化约7.87秒，预热约0.18秒，约8.15秒就绪；首帧年龄约67ms，后续7次结果约49～52ms；初始化/预热/推理线程ID一致，关闭后线程已退出。该复现只模拟同一静止图像的后续采集，不证明实机接近或抓取效果；未连接CAN/相机或移动机械臂。运行命令保持不变。

## 执行顺序

1. 预检配置、已接受的手眼标定和TAPIR CUDA/权重；实机入口的TAPIR构造失败时不分配相机或CAN。
2. 沿用 `run_profile.yaml.survey_seed` 及 `slot_approach.yaml` 的观察行为：先闭爪，到当前保存观察关节位，停稳后采集原图和法兰反馈。
3. 沿用双码ID4＋ID3联合PnP、两盒管口Z=+15mm投影及原HSV占用方法/阈值/采样偏移；同图左ID4独立PnP用于槽位基座坐标和源管搜索先验。
4. 所选槽号属于**盒1**，必须明确有管、无待复核标记。空槽、未知、重复/不一致的占用记录均拒绝，不会选右盒空槽代替。
5. 双码顶部投影建立TAPIR查询，闭合0mm后用停稳配对的新图重新投影并初始化17点；在同一视觉线程预热并等待新鲜预测，不要求初始口沿检测。
6. 复用V1.6抓取接近顺序：求解目标管上方30mm的抓取高位IK，跟踪就绪后以5%速度直接MoveJ到高位（法兰Z=0.225m，XY/RPY与低位相同），再以5%速度MoveL竖直下降30mm到法兰Z=0.195m。保持当前0/40mm档位，途中保留遮挡/低点数恢复。观察位运动保持原配置；抓取RPY读取源盒原 `rack_teaching.boxes.1.diagonal_rpy`。
7. 粗位置保持并设置/验证30mm，核对实际到位，转为逐帧检测：TAPIR中心/尺度 → 完整管口ROI → 浅色边缘 → 独立轮廓内RANSAC → 尺寸、轴比、弧段、红色口沿支撑、中心偏移检查 → 实测中心。先收到交接后的新鲜测量才进入伺服，停用自动切档/回退。检查失败不使用跟踪预测值冒充测量。
8. 固定法兰Z/RPY，30mm开度第一次对准至3px；暂停测量，收至13mm并停稳，恢复新图后再对准至3px。使用与盒2共用的PD及实测响应管理，方向为基座 `ΔX=-c_v、ΔY=-c_u`；每阶段均需连续两份新鲜停稳实测通过二维误差范数门限。单次最大XY修正2mm；细调还有单步/轮数/累计距离预算。
9. 预检从实际对准姿态开始的下降和抬升路径；停止视觉线程，核对实际姿态，固定XY/RPY竖直下降16mm，到法兰Z≈0.179m。
10. 以7mm目标开度闭爪，竖直抬升30mm，到法兰Z≈0.209m，保持并结束。无后续搬运、放置、松爪、回零或回观察位。

这些高度是**基座系法兰高度**。SDK TCP偏移保持零；113mm物理TCP偏移只在粗目标计算中补偿一次。夹持后实际开度可能高于7mm，本流程不据此自动判断抓取成功，不改写真实库存。

## 操作命令

先确保Piper X/v189、can0映射、相机序列号、工作空间和急停状态已核对；不要同时运行其他CAN控制程序或RealSense采集程序。下列实机命令会移动机械臂。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
```

先只到观察位，保留两盒占用图和所选源管的口沿检测图；此模式不加载TAPIR、不接近源槽：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K5 --execute --observe-only
```

先做XY对准，结束时仍为13mm开度，不下降、不闭爪抓取：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K5 --execute --align-only
```

完整单次抓取：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K5 --execute
```

修改本次跟踪接近速度，例如20%：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K5 --execute --align-only --approach-speed-percent 20
```

`--speed-percent 20` 是同一参数的简写别名。该参数同时覆盖MoveJ前往抓取高位、MoveJ到低位的速度（当前默认各20%），范围为1～100的整数；观察位运动、XY伺服、最终抓取下降和抬升速度保持各自配置。省略参数沿用配置，不写回YAML。启动打印 `[grasp-speed]`，本次有效速度随settings保存到 `run_report.json`。完整抓取也可使用该参数。

将K5换成**本次观察中盒1明确有管**的槽号。默认打开实时窗口：大绿十字为当前展示原图的实测中心，黄菱形为TAPIR预测中心，紫线为椭圆，红叉为期望像素。叠加标记不会画到另一张较新的相机图上。Q/Esc/关闭窗口请求停止；不弹窗可加 `--no-preview`，在终端Ctrl+C停止。

正常结束显示 `status: completed`、`phase: finished` 和结果目录；完整抓取停在抬升位置并保持夹爪。取消或失败时，在新鲜健康反馈可用时请求当前位置保持，然后停止视觉线程、相机、CAN通信并释放设备锁。不发送失能、复位、自动回零或自动重试。等待程序报告退出和设备释放后，再启动其他控制程序。

## 不连接设备的回放

复用一份已有双码同步观察，检查两盒占用、源管初始中心及粗接近路径；不加载TAPIR、不运行运动，也没有粗位置后的连续图像：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py K5 \
  --replay-observation test/group_3/20261017_192920_052910_box2_K8/_run/observation
```

仅检查一张已有原图，`--hint`是原图像素预测位置，`--pitch`是局部槽距，不是真值标签：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_grasp.py \
  --replay-image ../V1.6/results/2026-10-05/2/attempts/2/debug_images/servo_locked_low_001_initial_raw.png \
  --hint 339 336 --pitch 53
```

回放完成显示 `status: replay_completed`、`hardware_operated: false`。不要把历史图中的K5占用状态当作当前实物状态。

## 配置与输出

`grasp_only.yaml.observation_settings_path` 指向当前 `slot_approach.yaml`，直接复用观察位运动设置、PnP角色、手眼路径、工具偏移和两盒HSV参数。独立 `approach` 覆盖抓取法兰高度和30mm开度；RPY读取 `run_profile.yaml` 的源盒原抓取姿态，并在有效配置中记录来源。独立 `grasp` 控制PD、容差、速度、下降/抬升和预算；`tracking_high_above_approach_m=0.03`、`high_speed_percent=20`、`approach_speed_percent=20`控制跟踪接近，`tracking_jaw_switch.return_speed_percent=20`控制重建回退；恢复前进沿用对应接近速度，不使用放置粗接近速度。`detector` 控制口沿检测。原放置像素参考和人工装配不会加载或执行。

### 抓取PD及实际响应管理（2026-10-20）

抓取和盒2放置共用 `workflow/servo_control.py` 的PD与响应管理。抓取误差为本帧独立口沿实测中心减去源盒参考 `[339,336]`，不使用TAPIR预测或空槽下边界中点控制。配置固定 `pixel_to_base_axes: [[0,-1],[-1,0]]`，与盒2方向一致；Kp=0.00012 m/px、Kd=0.000005 m·s/px。删除旧 `jacobian_px_per_m`，不再求逆。源盒参考像素仍标为当前安装下未验证，不改写标定数据。

每次收爪或XY发令后，先用持续0.8秒的新鲜实际TCP反馈确认停稳，再从原视觉线程取得该时刻之后采集的新鲜口沿帧，与独立反馈监控保存的实际关节/法兰时间序列配对。检查配对姿态与停稳、当前姿态一致；不建立第二个相机或TAPIR实例。每步经过连续IK路径预检后发送MoveL目标，不再逐步要求达到理想XY目标；下一份停稳实测用于检查实际响应。Z/RPY、夹爪开度、取消、故障和0.25秒图像时效检查保留。

沿上次命令方向的实际位移低于 `max(0.10mm, 命令长度×15%)` 时，下一步比例放大1.8倍并重置D历史；连续4次无响应停止。实际运动后误差增加超过 `max(2px, 上次误差×25%)` 时，有限回退到发令前的实测位置，最多两次恢复；回退本身无响应则停止。两阶段切换重置D历史、无响应计数及步长比例，恢复总次数不重置。回退与放大命令同样计入步数和累计行程预算。

第一次对准使用3px门限、总45次运动和30mm累计命令行程；精对准保留3px二维误差范数门限、最多12次运动及6mm累计命令行程。每阶段连续两份不同帧达标才通过，确认帧不消耗运动次数。普通单步≤2mm；误差≤12px时≤1.2mm；13mm开度下另有≤1.5mm上限。保留195mm法兰对准高度、后续16mm下降、7mm闭爪和30mm抬升；下降前仍结束视觉线程。

`servo_report.json` 标为 `grasp_pd_servo`，记录每轮实测中心、采集时间、配对反馈、实际法兰姿态、PD/回退命令、响应判定、连续达标次数和最终步数/行程。命令保持原样；可先运行 `--align-only` 检查两阶段对准。粗接近期间复用跟踪恢复，交接到视觉伺服后采用检测失败即停止的策略，实机效果需另行验证。

离线验证：从项目根目录执行 `env -u PYTHONPATH .venv-tapir/bin/python -m pytest V4/test -q`，结果645 passed、无跳过、3条原有ONNX/Torch警告。覆盖部分跟随、无响应放大/终止、反向运动回退、两阶段连续确认、换开度重置D历史、原步数/行程限制、陈旧/预测结果拒绝、反馈配对及路径预检失败不发令。原12mm放置参考迁移测试固定到对应历史示教记录，避免最新30mm参考导致断言失效。验证对应Piper X/v189、can0配置，全部使用离线/模拟接口，未连接相机或CAN、未操作机械臂。

源盒期望像素 `(339,336)` 及响应矩阵沿用V1.6，配置明确记录 `reference_status: inherited_v1_6_unverified_at_current_mount`。相机安装或中心定义改变后的绝对对准关系尚未实机验证；它们不能由“拟合出了椭圆”自动证明。检测定义固定为浅色管口轮廓椭圆中心，未加入内外沿算法切换或多帧共识。

ROI随TAPIR相对初始帧的尺度增长，预留完整口沿及预测偏移空间，最大180px；不会把固定16px小块放大后当作完整管口。RANSAC仅在独立边界曲线内取样，避免把邻管的弧拼成一个椭圆；候选及精化结果都必须通过同一几何限制。

结果位于 `output/runs/grasp_only/`，离线结果位于 `output/tests/grasp_only/`。每次生成新目录：

- `observation/`、`rack_pose.json`、`slot_projection_pose.json`、`projection/`、`occupancy/box1/`、`occupancy/box2/`：原观察/占用证据。
- `source_prior.json`、`target_pose.json`、`approach_plan.json`：管口先验、实际法兰/TCP粗目标、高位关节目标及低位直线下降路径。MoveJ的关节插值采样只用于离线检查/诊断，不代表SDK实际轨迹，也不是碰撞认证。
- `tracking.jsonl`：逐帧TAPIR诊断、尺度及独立测量中心；仅用新鲜结果，默认0.25秒时效。
- `vision/`：初始、预/精对准、定期跟踪及失败时的原图、ROI/椭圆叠加、浅色掩码、边缘和测量JSON。
- `servo_report.json`、`pick_plan.json`、`run_report.json`：XY修正、下降/抬升预检、最终实测反馈、失败原因与清理记录。`physical_outcome`始终为`unverified`。

独立视觉线程持续处理接近运动中的图像。口沿检测错误、跟踪后端错误及陈旧测量会传给原运动反馈监控；驱动在阻塞运动等待和发送下一目标时检查该状态。已删除帧间绝对位移跳变判定；反馈监控、取消、IK、限位检查均保留。路径通过IK不等于完成实物避障认证。

## 验证范围

新增专项测试覆盖真实双码观察、两盒占用、空槽拒绝、合成及历史原图检测、缺失口沿/格栅/邻管/裁切拒绝、视觉陈旧与错误向运动监控传播、两段有界XY伺服，以及下降/闭爪/抬升和取消失败边界。

2026-10-19 19:05实机失败运行的观察图已用新路径离线回放：K5高位法兰为[0.317510,0.127438,0.225]m，高位IK及30mm直线下降检查通过；关节名义插值与下降合计30点。该回放没有运动过程图像，不能证明新路线中的目标可见性。此前214点是旧三段放置接近路线的数据，已被替换。实机XY对准后仍会重新预检最终下降/抬升。RTX5070Ti上的近景稀疏原图回放可执行TAPIR＋口沿检测，成功更新约53～57ms；存在小口沿检测拒绝及跨较大运动的稀疏帧跟踪失败，不能把候选比例当作精度或连续实机成功率。当前传统检测是保守单帧实现，失败会结束本次尝试。

未连接CAN/相机、未发送实机命令。先检查观察检测及仅对准结果，再执行完整抓取。全量回归中旧放置测试 `test_reference_is_real_taught_offset_with_explicit_width_transfer` 固定期望12mm，而最新人工示教文件记录30mm；本次不修改该标定或旧放置流程。
