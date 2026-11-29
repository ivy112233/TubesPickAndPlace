# 两观察位抓放与视觉对准

## 当前流程（2026-10-26）

完整GUI流程已加入放置前扫码入库。配置、模拟测试、扫码枪焦点要求、数据库与停止方式见
[README扫码入库说明](README.md#放置前扫码入库2026-10-26)。启用扫码的完整模式需要GUI提供接收器；
旧命令行 `--full-cycle` 会在连接硬件前拒绝，仅对准等前缀操作不受影响。

GUI默认速度：观察/运输30%，跟踪高位/末段接近/重建回退及恢复前进20%，
抓取XY伺服20%，放置XY伺服20%，抓放/抬升/按压MoveL10%。
命令行循环的观察/放置接近/运输仍默认10%，跟踪/重建、MoveL和两个XY伺服默认与GUI相同。
跟踪末段的30mm接近使用MoveJ；其速度独立于GUI运输速度与循环命令行的 `--speed-percent`，
读取 `grasp_only.yaml` 的高位/接近速度，重建回退读取同文件的 `return_speed_percent`。
已有实机记录与回退/恢复速度切换见 [跟踪接近速度分析](docs/tracking_approach_speed_20261023.md)。

观察位1保留 `config/run_profile.yaml.survey_seed`，观察位2保存在 `data/grasp_observation_2.json`。旧独立实验的 `grasp_observation_1.json` 保留，不替代全局观察位。

完整流程：观察位1确认盒2空槽并保存实际放置位 → 观察位2重新ID4四角PnP，计算盒1管顶粗坐标 → 开30mm初始化TAPIR，MoveJ到223mm、MoveJ到193mm → 首次合格口沿椭圆检测后停止TAPIR → 保持30mm开度，第一次XY对准≤3px并连续两帧确认 → 暂停视觉测量、收爪到13mm、验证开度并停稳 → 恢复视觉，用新图第二次XY对准≤3px并连续两帧确认 → 显式完整模式才下降抓取、抬升 → 保持实际夹持开度直接MoveJ回观察位1 → 到本次提供的扫码关节位，仅J6扫转等待编号+Enter → 保持、提交编号数据 → 持管回观察位1 → 到保存的盒2位放置 → 回观察位1用新双码图检查放置状态。

GUI入口为 `env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_cycle_gui.py --physical`，在窗口中选择盒1源槽和盒2目标槽后点击开始。省略 `--physical` 只演示界面步骤；不连接硬件。持管返回使用独立函数 `return_loaded_to_observation_1`，不调用包含空爪开度命令的 `move_to_observation()`；实际反馈和关节目标记录在 `loaded_observation_1_return.json`。其余抓取、放置和示教参考逻辑继续共用原实现。

当前抓取RPY统一为竖直 `[π,0,-π/2]`，法兰Z=193mm，SDK TCP偏移零，物理TCP偏移113mm。改成竖直姿态后重新计算粗XY及路径，不沿用旧倾斜姿态的法兰目标。

### 管口伺服判定简化

当前管口中心统一使用 `inner_rim_edge_v1`。按用户要求，删除交接及后续管口测量的
250ms处理/结果年龄看门狗，也删除PD入口重复的250ms检查；不再因正常检测或记录耗时而退出。
上一实测中心仅作为下一张图的ROI提示，不再检查其2秒年龄、3mm位移或0.005rad姿态差。
这些修改覆盖后文的历史先验门限说明。

必要条件保留：每步先停稳，再等待该次请求之后采集的新图；帧号/时间戳必须推进，
控制中心必须属于同一张图的真实内圈检测。取不到新结果时按单次10秒、伺服总180秒预算退出；
检测错误、视觉线程退出、取消、硬件反馈异常均继续传播。固定Z/RPY、IK路径、步长、
总行程和无响应处理保留。TAPIR接近阶段的跟踪保护与返回稳定帧检查仍独立生效。

`20261021_150702_084534_box1_F4_align_only` 已连续检测出第143～146帧内圈，
在第一步XY修正前因旧250ms发布结果检查退出；本次以超过250ms的模拟检测覆盖此回归，
并验证旧帧不能满足新请求、检测错误仍会退出。

## 仅从观察位2运行至对准

### 已对准后直接抓取

新增 `scripts/grasp_from_alignment.py --aligned-run <成功align-only目录> --execute`。
该入口不返回观察位、不初始化TAPIR、不重新对准、不放置；先检查保存记录确实完成两次对准，
再连接原相机/CAN并保持当前姿态，核对实际位置与保存位置相差不超过0.5mm、姿态不超过0.005rad，
确认13mm开度且停稳，再预检下降及抬升路径。之后下降16mm、以7mm目标闭爪抓取、抬升30mm并保持。
默认下降10%、抬升20%；位置已改变时拒绝下降，需要先重新对准。
`--check-only` 只检查保存记录，不连接硬件，也不验证当前实物状态。
结果写入 `output/runs/grasp_from_alignment/<时间戳>_box1_<槽位>/`。

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/grasp_from_alignment.py \
  --aligned-run output/tests/observation2_cycle/20261021_154510_229882_box1_F4_align_only \
  --execute
```

以下命令会实际移动机械臂。关闭其他控制和相机程序，确认Piper X/v189、can0、腕部D435序列号801212071416、工作区和急停。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_observation2_cycle.py K10 \
  --execute --from-observation-2 --align-only --speed-percent 20
```

K10替换为盒1有管槽位；此命令跳过盒2准备，不执行16mm抓取下降、7mm闭爪、抬管、转移或放置。对准结束名义高度193mm、开度13mm。无桌面时加 `--no-preview`；Q/Esc/关闭或Ctrl+C请求停止、健康反馈下保持。

`--speed-percent`范围1～100，默认10%，控制观察/接近/转移；XY伺服仍为独立30%与原步长限制。完整模式要求 `--full-cycle --target-slot H2`，不允许搭配 `--from-observation-2`。

## 跟踪与检测的明确分工

| 阶段 | 图像中心来源 | 控制方式 |
| --- | --- | --- |
| 观察位2 | 新ID4四角PnP＋槽位/15mm管顶几何＋手眼和实际反馈 | 粗基座目标 |
| 开爪后种子 | 管顶坐标投影到新的开爪图像 | 初始化TAPIR，不作为实测口沿 |
| 接近阶段 | TAPIR跟踪17查询点 | 按粗位置MoveJ/MoveL，不执行XY视觉闭环 |
| 接近中有效点不足 | 保持→返回最后稳定帧配对实际关节→新图中在稳定可见内点附近RANSAC拟合→实测中心重建TAPIR | 3个合格新帧确认后继续；最多6次 |
| 到位交接 | 视觉线程先清除接近途中的实测管口缓存，用当前TAPIR先验首次拟合当前粗位管口椭圆＋红色支持检查 | 成功后停用TAPIR及其恢复门控 |
| XY伺服 | 最近合格实测中心＋固定尺度约束ROI，在每张新图上重新检测同一管口椭圆 | 只有合格新鲜实测中心用于PD；不调用TAPIR，不检查跟踪点数 |

伺服保留身份/尺寸/质量门限、实际图像配对、新鲜度和有界最近实测先验：≤2秒、位移≤3mm、旋转≤0.005rad；已删除单独的Z变化≤0.5mm检查。椭圆检测失败、中心偏离身份区域或先验失效时保持退出，不扩大到邻管、也不用旧中心当新测量。

伺服直接复用原 `workflow/grasp_only.py:align` 和 `grasp_servo.py`，共用PD控制器：误差为新实测口沿中心减期望像素，Kp=0.00012m/px、Kd=0.000005m·s/px，轴映射 `ΔX=-c_v, ΔY=-c_u`。每步等待0.8秒静止、采新图和实际反馈，预检路径后发送小步MoveL。30mm开度第一次对准3px、暂停测量并收至13mm后第二次对准3px，分别连续2次确认；最大单步2mm、近目标通常1.2mm，总路径30mm、精阶段另有6mm预算。本次按用户要求更新共用抓取对准函数及抓取配置的授权哈希，放置和硬件文件保持。

## 接近阶段失效后返回最后稳定帧（当前实现）

每个合格跟踪帧保存配对实际六关节/法兰、原图、可见内点、内点中位位置及尺度。使用已有连续3帧健康确认门限；可见内点数必须大于8，低点数帧不能覆盖稳定记录。稳定快照保存在内存，触发恢复时冻结并落盘。

恢复顺序：

1. 有效点不足时冻结最后稳定快照，先保持当前位置并停稳，不改夹爪开度。
2. 运动线程用已保存的**实际六关节**执行一次MoveJ，返回稳定帧对应姿态，验证关节和法兰到位。沿用已有返回速度10%、15秒、最大单关节差0.6rad及目标限位/反馈检查，不回放旧控制指令或整段运动历史。
3. 返回完成后才允许视觉线程使用新拍图像；核对新图配对姿态与稳定快照一致。拟合提示来自稳定帧的可见内点中位数，尺度也来自该稳定帧，不再使用全局几何投影、失败帧位置或失败尺度。
4. 新图上用原浅色口沿RANSAC椭圆/红色周边支持门限拟合真实中心，再由同一视觉线程以这个中心重新初始化TAPIR。重建帧不算恢复，连续3个合格新跟踪帧之后才恢复原接近目标。

缺少真实配对稳定快照、冻结时快照超过2秒、返回失败、回到的姿态不匹配或拟合不通过，均保持退出。不会用几何投影替代缺失的稳定快照。该返回只在TAPIR接近阶段使用，到位后进入纯口沿XY伺服仍停用TAPIR。

每次恢复新增 `tracking_reseed/anchor_NNN.json`、`vision/stable_anchor_NNN/`，保存稳定帧图像、内点和实际反馈；`tracking_reseed/reseed_NNN.json`、`vision/reseed_NNN/`保存返回后新图、实测中心及确认要求。运行报告事件包含 `backtrack_executed: true`、稳定帧号和实际返回结果。

## 抓取参考和示教

按用户要求，共用放置夹爪中心，当前 `(340,334)`。原记录条件是193mm/12mm/盒2平面，保留原文件；当前抓取193mm/13mm的复用被显式记录，不能称为重新测得的抓取中心。

尚未保存抓取视差时，以共用中心作为临时期望像素，状态为 `placement_center_reused_grasp_parallax_not_taught`。抓取示教后自动读取 `grasp_parallax_latest.json`，以实际对准后同一口沿检测方法的实测中心作为期望像素。盒2放置下边界参考 `(338,317)` 不用于盒1管口伺服。

同一脚本增加 `--mode grasp|placement`，共用GUI/步长控件；抓取模式直接到竖直193mm、13mm开度进行XY示教。命令、按键、保存格式和完整目录见 [Grasp_Teaching.md](Grasp_Teaching.md)。

## 输出与观察位

仅对准输出：`output/tests/observation2_cycle/<时间>_box1_<槽>_align_only/`；完整流程输出：`output/runs/observation2_cycle/`。包含 `observation_start.json`、观察图/反馈、`source/`新PnP/粗位、`tracking_seed/`、`tracking.jsonl`、`vision/`、`servo_report.json`、`run_report.json`。失败另存 `vision/failure/` 的原图、标注和检测诊断。跟踪退休后，逐帧日志的tracking.backend为 `disabled_after_rim_handoff`。

完整模式的盒2准备保留 `destination/aligned_pose.json`；放置使用本次实际XYZ/RPY，默认不覆盖Z。释放后回观察位1，新图检查目标槽 `occupied`、`empty` 或 `unknown`，不依据命令执行推断成功，不自动重试。

重新记录观察位2需人工停稳后使用新文件，防止覆盖：

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/run_observation2_cycle.py \
  --save-observation-2 --observation-2 data/grasp_observation_2_reteach.json
```

后续运行加 `--observation-2 data/grasp_observation_2_reteach.json`。抓取示教使用的观察文件可在独立 `config/grasp_teaching.yaml.observation_2_path` 指定。

## 历史诊断与验证边界

以下保留之前运行的诊断；“伺服中继续重建TAPIR”的中间实现已被本页当前流程替代。

- `20261021_095425_429217_box1_K10_align_only`：起始关节2=-2.467°、关节3=+2.217°越出配置限位，低位竖直抬升IK拒绝。曾增加实际起点快照和启动关节限位检查；现按用户要求取消启动关节限位检查及启动竖直抬升，直接MoveJ到保存的观察位2关节角，保留实际起点快照和到位验证。
- `20261021_095938_231435_box1_K10_align_only`：首次椭圆中心约 `(346.76,330.28)` 后TAPIR尺度漂移收缩ROI导致拟合拒绝；旧程序未保存第93失败帧。保存图像的稳定尺度回放及CUDA重建见 `output/tests/observation2_cycle/20261021_101052_726425_K10_measured_rim_scale_replay/`。
- `20261021_102202_380795_box1_K10_align_only`：第77帧内点8触发重建，第101帧重新实测中心 `(347.2497,330.2028)`；正常0.25秒心跳误用于耗时重建，0.251002秒时退出，XY步数0。保持期间的工作时限与真实新帧时效已分开，旧JawSwitch保持；诊断见 `output/tests/observation2_cycle/20261021_103043_529785_K10_held_reseed_timing_diagnosis/`。当前XY伺服不再运行TAPIR，因此该恢复仅服务接近阶段。

所有代码验证使用保存图像、模拟设备和离线路径检查；未发送实机运动命令，未生成真实抓取示教，不能替代当前竖直视角的实机检测/运动验证。最新验证见 `output/tests/grasp_teaching/`。

验证：完整离线975项通过（3条既有Torch/ONNX警告，无跳过），最终相关专项149项通过；包括真实Tk控件测试和模拟设备。新竖直K10粗接近离线预检通过，保存图像口沿检测回放通过。报告：`output/tests/grasp_teaching/20261021_105645_461944_K10_vertical_offline_validation/validation.json`。未操作实机，未生成真实抓取示教数据。

当前返回观察位函数只被两观察位流程回观察位2、抓取视差示教回观察位2调用。两者均直接MoveJ到保存的关节角，不做启动竖直抬升或笛卡尔IK。保留实际起点快照、有效反馈、关节目标限位及新图像/实际反馈到位验证；原放置示教、旧抓取入口使用设备类的另一个同名方法。

本次返回稳定帧重建修正：完整离线983项通过（3条既有Torch/ONNX警告，无跳过），保存图像CUDA重建后连续3帧均17可见点/17内点。证据见 `output/tests/observation2_cycle/20261021_112915_915468_F4_stable_inliers_cuda_reseed_replay/validation.json`。返回动作使用模拟反馈，未连接CAN或相机，未发送实机指令。

## 粗位交接不能沿用途中重建的实测先验

`20261021_121458_734042_box1_F4_align_only` 已成功返回稳定帧33，并在帧96用真实中心重建TAPIR，随后到193mm粗位。错误发生在交接：途中311.006mm处的实测缓存被当作当前193.784mm处的搜索先验，距离121.966mm、至最后预测帧已3.703秒，触发原先验有效性门限；没有执行该交接帧的椭圆检测。

修正为视觉线程在阶段切换时调用 `begin_measurements()` 清空接近实测缓存，保留TAPIR已重建的跟踪状态，用当前跟踪位置/尺度重新取得粗位置首个真实管口中心；该中心才是后续纯口沿XY伺服的先验。没有放宽门限。75项专项通过；旧记录保存的帧147回放先复现旧拒绝，清空缓存后拟合通过、中心约 `(336.34,348.37)`。真实触发拒绝的后续帧未保存，不将帧147冒充它。报告：`output/tests/observation2_cycle/20261021_122118_343426_F4_coarse_rim_handoff_replay/run_report.json`。未操作实机。

## 检测候选与PD响应说明

椭圆拟合器可从局部边缘给出一个数学椭圆及其中心；这不意味着任何拟合候选都自动属于所选试管。现有检测另外使用红色周边支持启发式过滤：它没有真实中心标签，既可能排除白色架体边缘，也可能误拒。`20261021_122238_130123`第93帧离线回放候选中心 `(357.81,178.99)`、置信度0.650；整体支持54.2%、最弱象限8.3%，被原60%/25%规则拒绝。原失败标注未画出候选，专门复现图展示了拟合椭圆及支持方向，不把候选当作真实中心。

抓取和放置共用PDController、ResponseManager。命令由当前实测中心减示教期望像素计算，以当前实际XY加上本步修正，经EAIK及路径检查后发送MoveJ，不等待每步精确到位。下一轮停稳拍新图/读取实际反馈，沿目标方向移动≥max(0.1mm,命令长度15%)视为有响应；无响应增步1.8倍且受步长上限约束，连续4次无响应退出。实际移动后误差明显增大才退回前一步实际姿态；这不同于“无响应时一律回退”。固定Z/RPY、路径/行程约束保留，与放置一样不作为每步XY到位精度检查。

本次删除最近实测先验的独立0.5mm Z差检查，并增加0.72mm Z变化的回归测试。另修正纯口沿预览误写“TAPIR predicted”的文本：现显示“Previous rim ROI hint”，表示前一帧实测中心只是ROI先验。
