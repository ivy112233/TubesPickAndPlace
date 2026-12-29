# Piper X 白桌放盒真机验证

[整盒搬运首页](../README.md) · 本页命令默认从 `projects/box_transfer/` 执行。实验权重、数据和报告的路径相对于该目录，需在保存了对应批次的工作站上查看。

## Roll-JEPA 白桌放盒

`--policy roll-jepa-e3-c` 选择[按运动转折调节历史梯度的 E3-C](../experiments/roll_jepa/e3_history_20261228/models/E3-C/place/full50_42/policy.pt)，`--policy roll-jepa-e2` 选择[阶段事件加权 E2](../experiments/roll_jepa/e2_events_20261228/models/place/full50_42/policy.pt)，`--policy roll-jepa` 选择[原版 E0](../output/roll_jepa/20261227_white_table/place/full50_42/policy.pt)。三个版本均使用放盒 50 条全量权重。预检校验任务、权重哈希、输入规格、P0–P5 路径、P5 正逆解及 CUDA。离线时省略 `--wrist-serial`，避免枚举现场相机。回放按示范图像和实测反馈核对时间集成、逆解与撤手结束条件。示范 27 已参与全量训练。

```bash
./box-arm validate --policy roll-jepa-e3-c
./box-arm replay-roll-jepa --version e3-c --task place --trial 27
```

下列真机命令按最近验证记录中的 D435i 举例。启动前请[核对搬运臂的 USB-CAN 和现场接线](../README.md#验证前核对搬运臂)，检查腕部相机序列号和路径净空。`--wrist-serial` 只选择腕部相机。单次验证、批测和工位录制都按 `box_transfer` 的 USB-CAN 序列号绑定 B 臂，批次内不自动换接口。原放盒训练腕部是 D435，当前工位若换为 D435i，视角和成像差异可能影响输出。

```bash
./box-arm validate --policy roll-jepa-e3-c --side right --wrist-serial 140122074456 --execute
```

1. 左键点左侧 D455 白桌目标中心，检查绿框。确认 B 臂空爪停稳、右侧盒子就位、人员已离开运动范围且实体急停可用后，聚焦窗口按空格。固定轨迹抓盒到 P5，停稳和持盒检查通过后自动转入策略，无第二次确认。
2. 每拍用当前双图、固定框中心和最近最多 17 拍实测反馈，预测 16 步相对 TCP。按各自查询锚点解码，再按原时间权重集成最近 16 拍。推理端先将开度限制在 0–90 mm。记录中的动作块是限幅后的 16×7。控制频率为 30 Hz，历史断拍或目标变化时停止。保留 IK、关节限位、速率、跟随偏差、观测时效及超时检查。
3. 默认沿用松爪、收爪、推送、撤手和连续静止的判据，预测静止检查读本模型全部 16 步。正常结束请求原位保持，不自动回零。策略时限默认 60 秒。按 Esc 或小写 `q` 请求中止，策略阶段也可按小写 `s` 提前结束。核实保持反馈及实际落点。

切回同坐标表示的 ACT 时用 `--policy act-relative`，绝对关节角 ACT 用 `--policy act`。请先结束上一轮并确认现场状态，再启动另一个进程。各策略保持原有的结束方式。记录位于 `output/place_on_table/`。取盒另见[取盒验证](pick_validation.md)。

## 四基线 ACT 随机批测

```bash
./box-arm validate --policy act-baselines --wrist-serial 140122074456 --execute
```

去掉 `--execute` 可检查抽样、取盒路径、四份权重的 SHA-256、动作定义和 GPU 推理，不下发运动指令。当前工位的 D435i 需要上面的序列号。默认取右侧盒。四种动作表示各运行 3 次，顺序随机，从 50 条已核验示范的目标中心中无放回抽取 12 个不同的 98 × 93 框，窗口锁定该轮目标。指定 `--seed` 可复现顺序和选框。

### 四策略共用三个目标的窗口实验

`--baseline-windows` 让绝对关节角和绝对 TCP 每 50 拍重规划，相对关节角和相对 TCP 每 30 拍重规划。预测长度均为 50 拍。绝对组没有重叠，相对组有 20 拍重叠，按原时间权重集成各自还原的绝对目标。省略这个参数时仍逐拍重规划。下面的命令只做预检。

```bash
./box-arm validate --policy act-baselines --baseline-windows --side right --seed 20261217 --wrist-serial 140122074456
```

加上 `--execute` 后先打开 D455 选框窗口。窗口实验不读取示范位置，在白桌 ROI 内均匀无放回抽取三个能完整容纳固定框的整数像素位置。按 R 重抽，或用左键依次选 3 个不同中心、右键撤销。按 Enter 锁定，Esc 取消。每组四轮使用同一框，组间轮换策略顺序。预检时未传入坐标则展示初始随机抽样。若重抽或手选过，以锁定时打印的六个坐标为准。

窗口模式保持 30 Hz 的反馈、限位、限速和结束判定。满足前推距离条件后，每拍补做的预测仅供撤手静止判定使用，不会提前替换控制计划。`actions.csv` 中的 `latest_query_tick` 和 `plan_step` 指最新控制计划的起点和当前索引。没有推理的拍次在数据库中保留观测和实际执行记录，`chunk_f32` 为空。批测可用 `--batch-root` 指定记录父目录。恢复时保持原种子、窗口选项和取盒侧一致，使用启动日志的 `--goal-centers x1 y1 x2 y2 x3 y3` 和 `--start-trial N` 跳过重新选框。

### 逐轮操作

1. 每轮开始前，核对相机、目标框、空爪停稳和盒座。确认当前位置到 P0、取放、撤手和回零路径净空，手已离开，点击右下角绿色的 **盒子已就位，确认并启动**。批测只接受按钮内完整的鼠标按下和松开。空格、Enter 和点图均不启动。等待期间只读取反馈。上电待机、示教已结束或 CAN 可接管时，启动无需先回零，也不按实测起始角是否落在指令限位内拦截。反馈过期、控制器故障、正在拖动示教或未停稳时，窗口显示原因并锁定按钮。点击灰色按钮不会创建试次、重开窗口或预先排队。状态恢复后按钮变绿，仍须重新点击。取到独占控制权后再次核对接管条件，未通过则留在原窗口。沿用原取盒流程，待机或示教结束时先接管 CAN 并保持，夹爪张开到 90 mm 后按 10% 速度 MoveJ 到 P0。P0 目标和后续策略指令仍检查限位。
2. 抓取到 P5 后自动检查姿态和夹持，检查通过后 ACT 接管。相对关节和相对 TCP 均在各自查询时还原绝对目标后再做时间集成。四组都按实测 TCP 与未来 50 步的 TCP 位移判断结束，沿用下文的松爪、收爪、推送、前进、撤手和连续静止条件。它只判断动作流程是否结束，实际落点由人工核验。
3. 正常结束后等待停稳，检查撤手距离、夹爪开度和工具姿态，从实测位置保持姿态沿基座负 Y 退至桌外，再沿预检的关节路径回零。模型净空检查只覆盖桌面和机械臂模型，现场需留意线缆、相机和其他障碍物。等六轴已停稳、保持已确认并出现下一轮等待画面后，再放回盒子，手离开后点击同一按钮。第 12 轮也会回零。
4. Esc、q 或关闭窗口中止，策略运行中 s 提前结束。上述操作、超时、相机故障、预检失败均中断批次，已下发运动时请求原位保持，不从未确认的姿态自动回零。保持需要 CAN 和控制器反馈，遇险使用现场急停。确认空爪停稳、当前位置到 P0 的路径净空后，可用原命令追加 `--seed 原种子 --start-trial 轮次` 从指定轮次另开一份记录。

批次保存在 `output/place_on_table/<北京时间含微秒>_baselines/batch.json`，每轮单独保存 `result.json`、目标图、动作、预测、双相机记录和视频。回零通过后才允许进入下一轮，前一轮视频合成期间请等待。单次 ACT、V9-A 和 DP 的操作保持不变。

## 原版相对 TCP 短时间集成实验

下面的预检使用右侧盒座和固定目标框。加上 `--execute` 后由操作员核对绿框、空爪、盒位和净空，在窗口点击启动单次实验。

```bash
./box-arm validate --policy act-relative --side right --ensemble-steps 10 \
  --goal-box 98 94 196 187 --wrist-serial 140122074456
```

每拍预测 50 步，按查询时实测 TCP 恢复绝对位姿。第 t 拍只集成起点在 t−9 到 t 之间、覆盖本拍的计划，沿用旧到新的指数权重。撤手检测仍读完整的 50 步预测。单轮记录在 `result.json` 保存 `action_horizon`、`query_interval_steps` 和 `ensemble_window_steps`。正常撤手后沿用批测的退出预检和回零流程。

## V9-A 单模型下框测试

以下命令执行预检，枚举相机并加载指定权重，不驱动机械臂。腕部序列号对应本次测试中拍到夹爪的 D435i。

```bash
./box-arm validate --policy act-relative \
  --checkpoint output/placement_policies/20261214_goal_attention_v9/A/final.pt \
  --side right --goal-box 112 209 210 302 --wrist-serial 140122074456
```

`--checkpoint` 仅用于单模型相对末端 ACT，与 `--run` 互斥。可选的 `--wrist-serial` 只覆盖当前进程的腕部 D435 或 D435i。V9-A 使用原有 50 步位置集成，推理时同时读取带绿框的图像和框中心坐标。按空格前重新选框时两者一起更新，启动后锁定，最终框保存在 `result.json` 的 `goal_xyxy_px`。

加 `--execute` 后先核对目标框与取放全程路径，再按空格启动。ACT 在 P5 停稳并通过检查后自动接管，无需按 Enter。策略运行时按小写 s 可提前结束，Esc 或小写 q 中止。默认时限 60 秒，`time_limit` 仅表示达到时限。

### V9-A 推盒撤手后自动结束

50 步相对末端单模型 ACT 在加载编码器目标向量方案（`site=encoder`）时默认开启。预检和执行都会打印启用提示。加 `--no-auto-finish` 可关闭。其余策略的退出方式不变。

1. 复用下文单模型增量模式的松爪、收爪、推送位置判据，只读取反馈，不改变动作集成。确认推送后开始记录实测 TCP Y 峰值。
2. 从推送确认时的实测 TCP 位置沿基座 Y 正方向前进至少 70 mm，随后从峰值回撤至少 15 mm，才检查静止条件。若重新前推使撤回量小于 15 mm，重新计时。
3. 每次取最新动作块的 50 个相对 XYZ 向量，计算各自的欧氏长度。连续 16 拍（30 Hz 下首尾约 0.5 秒）所有长度均须 ≤ 5 mm，且窗口内实测 TCP 的 X、Y、Z 各轴极差均须 ≤ 2 mm。丢拍或预测超限会清空窗口。
4. 记录并下发满足条件的当拍指令后，结束策略循环，按原流程请求保持。`result.json` 的 `outcome=withdrawal_complete` 表示达到撤手结束条件。检查 `hold.confirmed` 确认实际停稳。`post_push_finish` 保存门限、阶段拍号和触发窗口测量值。

上述推送和撤手依据机械臂运动估计，未验证爪盒接触或盒子完全入框。放置质量仍需单独评价。

## 松爪后切换 ACT 的下框测试

以下命令只做预检。加 `--execute` 打开窗口，核对框和全程路径后按空格，取盒至 P5 后自动切换。

```bash
./box-arm validate --policy act-relative --hybrid-act --side right --goal-box 112 209 210 302
```

`--hybrid-act` 与 `--incremental-y` 互斥。前者默认使用 `20261213_joint_goal_act` 搬运，实测松爪达到下文第一项后，再连续 3 拍开度至少 88 mm，从下一拍开始采用 `20261211_194823_act_relative_tcp`。两个模型都对当前双相机帧和实测状态推理。原版在切换拍重建位置历史，权重从 1/8 逐拍升到 1。推送使用原版 50 拍位置平均。

满足下文全部阶段条件后，若原版预测第 1、8 步相对 Y 为负，且第 50 步小于 −5 mm，最近 8 拍 Y 位置平均的权重增加 1/8，反之减小 1/8，限制在 0 到 1 之间。连续 8 拍符合后锁定短窗，其他维度保持原时间集成。阶段识别不代表动作已完成。

记录格式 v3 在 `ticks.chunk_f32` 和 `base_chunks.chunk_f32` 分别保留联合监督与原版动作块，`tcp_targets` 保存实际融合目标。按 tick 关联。查看 `result.json` 的 `y_phase_ticks`，其中 switch 是交接首拍，base 是完全由原版控制的首拍，withdraw 是确认撤手意图的拍号。

## 单模型分阶段增量模式

联合监督相对末端 ACT 可用以下命令离线检查权重和配置。指定 `--incremental-y` 启用分阶段 Y 轴集成，仅支持 `act-relative`。省略此参数时保持原位置集成。

```bash
./box-arm validate --policy act-relative --run output/placement_policies/20261213_joint_goal_act --incremental-y --side right --goal-box 121 178 219 271
```

分阶段模式使用当前白桌的基座坐标与夹爪实测开度。搬运、放置和接近盒面期间沿用 ACT 的位置集成。按顺序检测下列状态，每项都需要连续 3 拍且 TCP 高度在 95–150 mm。

1. 在 Y ≥ 250 mm 时松爪到至少 70 mm。
2. 退到 Y ≤ 230 mm 后收爪至不超过 10 mm。
3. 开度在 25–55 mm 且 Y ≥ 234 mm，判定开始推送。这是位置判据，不能证明盒子已经移动。

确认推送后，用 8 拍平滑过渡到最近 8 拍的单拍 Y 位移平均。进入纯增量阶段后，同时检查本拍的增量为负、最新预测第 1 步与第 8 步都在实测 Y 后方、第 50 步比实测 Y 低超过 5 mm。连续 8 个控制拍满足时确认撤手，丢拍或任一条件失效将重新计数。

从确认撤手的当拍起，Y 只对该拍及以后查询的绝对目标做原 ACT 时间加权，最多 50 拍。用 8 拍从增量平均过渡回位置平均，持续到本轮结束。不会清除 X、Z、旋转或开度的历史。关节保护、逆解、限幅与停止条件不变。该逻辑依靠模型预测识别阶段，不强制后退固定距离，也不会自动判定成功。

`result.json` 的 `y_phase_ticks` 记录各阶段确认拍号。当前 `y_aggregation` 为 `position_push_increment_8_withdraw_position`，`withdraw` 表示开始恢复位置集成。旧记录中 `mean_increment_last_8` 表示全程增量模式，`position_then_push_increment_8` 表示推送及撤手均使用增量模式。示范规划的撤手距离为 45 mm，验证时结合实测末端从推送最远点到停止时的 Y 变化、最后画面的夹爪与盒子间隙，以及盒子是否被带回判断。

在 `projects/box_transfer` 下选择一种策略运行。前两条命令启动 DP 和绝对关节角 ACT。第三条使用末端相对位姿 ACT，预填上次右侧红盒的目标框。

```bash
./box-arm validate --policy dp --execute
./box-arm validate --policy act --execute
./box-arm validate --policy act-relative --side right --goal-box 121 178 219 271 --execute
```

省略 `--execute` 可预检所选盒位的 P0–P5 轨迹，加载实际权重并用双路输入完成 CUDA 推理预热。默认使用右盒座。左盒座加 `--side left`。程序从 `config/teleop/place_on_table.json` 读取示教记录，从采集用相机配置读取 D455、腕部 D435 的实物序列号。真机验证忽略该配置的 `can_port`，仅使用已通过身份核验的搬运臂接口。

## 操作

1. 使用采集时的相机安装和白桌位置。夹爪为空，搬运臂停稳。把盒子放到所选盒座，手退出工作区。
2. 在窗口检查左侧全局 D455 和右侧腕部 D435。ACT 启动前须在左侧白桌画面单击目标中心，或用 `--goal-box` 预填。程序使用固定 **98 × 93 像素**绿框（640 × 480 原图，宽高取 50 条示范标注的中位数）。再次单击可换位置。框无效时按空格不会抓盒。
3. 确认从当前位姿到 P0、后续抓盒和策略放置全程的路径净空，按**空格**抓盒。ACT 的目标框随即锁定。机械臂完成 P0–P5 后检查关节停稳、末端位置与姿态、夹爪状态和双相机反馈，然后直接启动 ACT。当前盒型 P5 实测夹爪开度须在 52.0–57.5 mm 内，超出范围则中止。此范围根据近期 P5 持盒读数 52.4–52.5 mm 和已有盒型开度上限选取。开度只能筛查明显异常，无法证明夹持可靠，现场仍需观察。DP 保留 P5 选框和 Enter 确认。
4. V9-A 可自动结束，策略运行期间也可按小写 **s** 提前结束。**Esc、小写 q 或关闭窗口**可以在取盒、等待选框和策略执行期间停止。程序会请求六轴按当前反馈原位保持，保留当前夹爪指令。策略阶段默认最多 60 秒，可用 `--max-seconds` 调整。操作结束后机械臂停在现场位置。

## 模型和动作

DP 和绝对关节角 ACT 的默认训练目录为 `output/placement_policies/20261211_1412`，由该目录的 `results.json` 选择 ACT 的最佳权重或 DP 的精调最佳权重。可用 `--run` 选择另一个同格式的目录。GPU 进程使用训练时的 `umi_blackwell` 环境和作者代码缓存，CAN、相机和抓取过程使用项目原有的 Python 环境。

D455 在原图上画 3 像素绿框。双相机随后按训练导出方式先缩至 320 × 240，再以 160 × 120 RGB 输入模型。DP 和原版 ACT 的动作为六轴绝对关节目标（弧度）和夹爪总开度（米）。控制频率沿用这批权重训练用的 30 Hz。

- **ACT** 每拍调用作者的 ACTPolicy，输入当前双相机画面和机械臂状态。时间集成包含当前预测和历史块中指向本拍的动作，按作者代码从最早预测到最新预测使用指数权重（系数 0.01）。本次权重的块长为 50 步。[ACT 原论文](https://arxiv.org/abs/2304.13705) · [作者推理代码](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/imitate_episodes.py#L256-L271)
- **末端相对位姿 ACT** 默认加载 `output/placement_policies/20261211_194823_act_relative_tcp/act/best.pt`。每次查询以该次实测关节对应的 TCP 为锚点，将 50 步的基座系位移和工具系相对旋转还原为绝对位姿。对指向当前拍的目标按 ACT 权重平均位置、开度和朝向（SO(3) 加权旋转均值），由当拍关节反馈选择连续逆解，再进入原有关节限位、0.15 rad 偏差保护和单拍限幅。P5 之后 SDK 速度为 30%。若逆解、保护或时限检查失败，会原位保持并记录原因。
- **Diffusion Policy** 使用现有 EMA 权重和作者的 `predict_action`。按作者真机脚本用 16 步 DDIM 采样，每 6 个控制拍重新观测和规划。模型全时域 16 步、观测 2 步，作者接口从第二个时间点返回 15 个动作。双相机和关节、夹爪反馈按相机时间对齐。每块以最新观测时间为起点，在接收时丢弃已过时和未来 10 ms 内的动作，旧块可执行到新块接续。Piper 适配层逐拍向 CAN 下发关节和夹爪指令，整块过期时停止。作者的 UR 实验默认控制频率为 10 Hz。[DP 原论文](https://arxiv.org/abs/2303.04137) · [作者真机推理脚本](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/eval_real_robot.py)

执行器沿用抓盒的 CAN 独占与中断保持机制。对策略输出检查关节限位，并将原始预测及上一下发目标与实测六轴比较，单轴偏差超过 0.15 rad 即中止。P5 停稳并完成交接后，ACT 和 DP 均使用示范采集的 SDK 速度设置 30%，该配置记入本轮 `result.json` 的 `policy_sdk_speed_percent`。下发的关节目标按项目已有的 0.48 rad/s 限速。P5 确认交接后，每拍将策略第七维的连续开度从米换算为毫米，并裁剪至任务配置的夹爪行程（当前 0–90 mm）。松爪时机和后续收爪均由策略决定。相机、反馈或控制动作超时同样触发停止。现场仍需观察是否碰撞、盒子是否真正放稳。停止后的终端会报告六轴保持是否得到反馈确认。

## 记录和离线验证

每次按空格开始的验证保存至新的 `output/place_on_table/<北京时间含微秒>_<策略>/`。其中 `goal_d455.png` 是 P5 交接时的目标框画面，`actions.csv` 按控制拍记录实测状态、模型预测、实际下发值、参与当前动作的最新查询拍号（`latest_query_tick`）及该块的动作下标（`plan_step`），`result.json` 记录权重、相机、目标框、结束原因及停止保持反馈。操作员决定实际放置结果。

### 双相机视频

ACT 测试结束、确认保持并释放相机及推理进程后，自动将两路画面并排导出到本轮目录的 `cameras.mp4`（H.264，1280 × 480，30 fps，无音频，需支持 libx264 的 FFmpeg）。左侧是带目标框的 D455，右侧是腕部相机。视频不含窗口状态栏或桌面内容。

- 抓盒时只在独立线程空闲时压缩预览帧，按时间戳保存在内存中。ACT 接管后直接复用下文的原始帧，策略循环中没有新增视频编码。画面断拍时沿用上一帧以维持时间线。
- 未确认保持时跳过自动导出。若中断、未进入 ACT 或编码失败，内存中的抓盒画面无法补导。已有的 ACT 记录可用以下命令导出策略阶段，脚本保留已有的同名视频。

```bash
../../.venv/bin/python scripts/export_placement_video.py output/placement_validation/20261214_210341_act-relative_52031627
```

### ACT 原始记录

ACT 从 P5 交接后的首次策略查询起，自动在同一目录写入 `act_trace.sqlite3`。SQLite 的 `ticks` 表按控制拍号 `tick` 主键关联数据。可用 `tick / 30` 定位停滞时段，并按同一拍号对照 `actions.csv`。`result.json` 的 `act_trace.ticks_saved` 是已提交的记录数。图像编码和逐拍事务在后台执行；写入失败或积压会结束本次验证并报告原因。

同目录的 `timing.csv` 按 `tick` 记录 ACT 每拍的单调时钟耗时（毫秒）。控制时只在内存标记时间，退出控制后统一写盘。异常退出时保留已进入的阶段及错误，未执行的阶段留空。进程被强制杀死或断电可能没有此文件。

- `start_late_ms` 为相对计划拍首的延迟，`budget_ms` 为实际可用时间。`pre_dispatch_ms` 为当拍开始至下发前检查的耗时，`margin_ms` 为该检查时至截止时间的余额，非正值会中止下发。
- `feedback_ms` 含机械臂轮询和状态检查，`capture_ms` 含写入队列检查和观测选择。`preprocess_ms`、`ipc_send_ms`、`inference_wait_ms` 分别为图像和请求准备、请求发送、等待推理返回并接收校验。等待时间包含进程调度及通信。
- `decode_ensemble_ms` 包括动作解码、结束判定与集成，`ik_ms` 为逆解，`limits_ms` 为指令检查。`send_joints_ms` 与 `send_gripper_ms` 为两次下发调用耗时，`action_log_ms` 包含动作记录与提交后台队列。`total_ms` 截止到提交记录，不包含后台图像编码或下一拍等待。

| 字段 | 内容 |
| --- | --- |
| `d455_png`、`d435_png` | 同一次查询选中的两张 640 × 480 无损 PNG。D455 包含输入策略的固定绿框，D435 为腕部原图。两张图均在网络输入缩放前保存。 |
| `started_mono_s`、`d455_mono_s`、`d435_mono_s` | 控制拍开始及实际选中两帧的主机单调时钟秒数，可检查帧龄、复用和双路时间差。 |
| `joints_unix_s`、`gripper_unix_s`、`qpos_f32` | SDK 反馈的两个 Unix 时间戳（秒），以及送进模型的六轴反馈（rad）和夹爪开度（m）。 |
| `chunk_f32` | 此次查询的完整动作块，按 `(action_horizon, 7)` 排列。第 0 行是新块对本拍的预测。最后一列为夹爪开度（m）。 |
| `ensemble_f64` | 本拍经过时间集成的七维目标，保留执行器限幅前的值。 |
| `sent_joints_f64`、`sent_gripper_m`、`error` | 六轴目标和夹爪开度在各自 SDK 调用成功返回后分别记录。中断拍保留已获得的数据，缺失项为 SQL NULL，异常原因写入 `error`。 |

末端相对位姿版的 `result.json` 标记 `action_representation=relative_tcp`，录制格式版本为 2。`chunk_f32` 保存原始相对动作；`tcp_targets.xyz_quat_width_f64` 保存按查询锚点还原、时间集成后的基座位姿和开度（XYZ 米、xyzw 四元数、开度米）。`ensemble_f64` 与 CSV 中的 pred 保存逆解后的绝对关节目标和开度，可与 sent 和 actual 直接对照。逆解失败的拍仍可读取已保存的末端目标。

数值块按小端、行优先存储。用 `np.frombuffer(chunk_f32, "<f4").reshape(-1, 7)` 读取完整动作块，用 `np.frombuffer(ensemble_f64, "<f8")` 读取集成目标。复算绝对关节角版第 `t` 拍时，从每个覆盖该拍、产生于 `s` 拍的块取第 `t-s` 行，按查询从早到晚使用 `exp(-0.01 * arange(块数))` 加权平均。读图可直接用 `cv2.imdecode(np.frombuffer(d455_png, np.uint8), cv2.IMREAD_COLOR)`。

- 使用五条留出示范各自 P5 开始的第一秒双相机与机械臂数据，通过真实 GPU 权重和模拟 CAN 验证交接与调度。ACT 五条、DP 四条运行至一秒终点。DP 在第 1 条的首个 J5 目标与实测相差 0.403 rad，保护在下发前触发。这项回放只覆盖策略接管阶段。本版回放记录（`output/placement_validation/offline_author_rollout_20261211_183635/replay.json`）
- 在同五条留出示范、相同的 160 个离线验证起点上，16 步 DDIM 的六轴平均绝对误差为 0.56°，夹爪为 2.29 mm。本机单样本预热后的推理约 53–72 ms。原 100 步 DDPM 约 336 ms，超过当前 200 ms 的重规划周期。
- 使用第 38 条示范画面、真实 ACT 权重与模拟执行器，按 30 Hz 连续回放 90 拍，逐拍核对双路 PNG、原始块复算的集成结果和模拟下发目标。
- 测试命令如下。项目套件 99 项通过，1 项已有的 HDF5 导出测试因项目环境缺少 h5py 跳过。该导出测试在训练环境单独运行通过。

```bash
source ../teleop/install/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD/src:$PWD/..:$PWD/../../pyAgxArm:$PYTHONPATH" ../../.venv/bin/python -m pytest test -q -rs
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/miniforge3/envs/umi_blackwell/bin/python -m pytest test/test_training_export.py -q -rs
```

## 末端相对位姿版预检记录

使用右侧盒座、D455 框 `121 178 219 271`。新旧 ACT 的正式入口均已完成 P0–P5 轨迹检查与 CUDA 预热。新版另外通过了 P5 处的 TCP 还原与逆解回环检查。上述 pytest 命令在此次修改后分别为 106 项通过、1 项因 h5py 跳过，以及训练环境 2 项通过。

用上次 30% 真机记录中的双相机帧和实测反馈回放，新版通过了 P5 后最初 60 拍及第 56 秒附近的 50 拍。全程回放在第 867 拍按原有 J6 偏差保护停止。此回放使用旧策略实际走过的轨迹。两个窗口（`output/placement_validation/offline_act_relative_20261211_212559_tOgP/report.json`） · 全程回放（`output/placement_validation/offline_act_relative_20261211_212559_tOgP/full_report.json`） · 保护触发拍（`output/placement_validation/offline_act_relative_20261211_212559_tOgP/guard_check.json`）

## 多阶段任务学习 V1

使用右侧盒座、固定 D455 框 `111 153 209 246` 和三份独立的相对 TCP ACT。[验证入口](../scripts/validate_placement.py)核对 P0 至 P5、参考轨迹、推盒模型净空和三个阶段权重。以下命令仅预检。

```bash
./box-arm validate --policy act-relative --multistage-v1 --wrist-serial 140122074456
```

带 `--execute` 时打开双相机现场窗口。仅在现场确认空爪停稳、右侧盒子就位、取放路径净空且人员远离后点击「盒子已就位，确认并启动」。程序从当前位置开始取盒，不能从持盒位接续。Esc、Q 或关闭窗口中止，S 可在策略阶段提前结束。结束时请求原位保持，不自动回零。检查 result.json 的 hold.confirmed 与夹持状态。

[状态机](../src/tube_box_transfer/policy/multistage.py)检查反馈，按阶段切换模型并清空上一段预测。搬运时保持 50 mm 夹持命令，到位后程序张开至 90 mm。退爪调姿由第二个 ACT 控制，推盒时切到第三个 ACT，前 8 拍渐变衔接位置，按 40 mm 开度推送。到位确认后程序沿基座负 Y 撤手 45 mm。程序控制拍的 plan_step 为 −1，原始动作块为空。示教路径只用于范围检查。推盒终点由目标框拟合值及当前盒心共同判断。

### 2026-12-15 右侧红盒

两次均完成 P5 交接，开度 52.5 mm。两次都未松爪，停止后的六轴保持均收到反馈确认。没有调姿、推盒和最终落点数据。

- 第一轮（`output/placement_validation/20261215_135843_act-relative_a4ea3d79/result.json`）在第 394 拍实测 Y 达到 295.004 mm，触发额外的 295 mm 截断。按现场要求已移除此单独条件。原帧回放中下一目标 Y 为 294.62 mm，保持夹持。
- 第二轮（`output/placement_validation/20261215_140204_act-relative_80c2ea60/result.json`）从复位后的盒座重新取盒。实测 Y 最高 295.73 mm，随后回落。只有第 503 拍同时满足松爪位姿和夹持开度条件，该拍没有停稳。第 526 拍实测 Z 为 109.69 mm，低于 110 mm 下限，在新一拍推理与下发前中止。上一次下发目标 Z 为 110.13 mm。最后实测夹爪开度 52.3 mm。

逐拍复核（`output/placement_validation/diagnostics/20261215_multistage_v1/analyze.log`） · 第一轮视频（`output/placement_validation/20261215_135843_act-relative_a4ea3d79/cameras.mp4`） · 第二轮视频（`output/placement_validation/20261215_140204_act-relative_80c2ea60/cameras.mp4`）

## 多阶段任务学习 V2

使用右侧盒座和固定框 `111 153 209 246`。在项目根目录运行以下预检，不启动机器人运动。

```bash
./box-arm validate --policy act-relative --multistage-v2 --wrist-serial 140122074456
```

- **ACT-1** 从 P5 搬运至桌面，执行松爪和张爪退出。用最新动作块的第一步开度判断意图，以 70 mm 为两档命令的中点。只有实测及候选 TCP 均进入示范放置高度附近且已伸至放置区，才允许从 50 mm 切到 90 mm 并保持张开。该检查是几何估计，没有接触力反馈。没有单独的 295 mm 上限。
- **ACT-2** 在实测张开并退至示范收爪区后接管收爪、调姿、调开度和接近。切换时清空历史动作块。实测收拢后重新调整到推盒开度并到达初触区才转交第三段。
- **ACT-3** 用自身的 Y 预测决定推送和回撤。最新 8 个动作块各取相隔 32 拍的 Y 差计算平均速度，按 2 拍提前量换算成相对当拍实测 Y 的目标。其余维度沿用 50 拍平均。换向没有预设的 Y 终点命令或固定撤手轨迹。观察到向前推进、回撤并停稳后结束，保持原位。

程序仍检查夹持异常、工作空间外界、局部姿态、最低高度、推送越界、盒心丢失、逆解与关节限位、通信和时限。V2 仍需现场确认空爪、盒子复位与路径净空。上轮持盒停止的状态不能直接启动从头取盒。现场窗口的启动、停止与结束保持沿用 V1。撤手结束不代表已核对红盒最终落点。

训练与评估（`output/placement_policies/20261215_multistage_v2_retreat/README.md`） · 固定目标离线回放（`output/placement_validation/diagnostics/20261215_multistage_v2_retreat/replay.json`） · V1 两轮记录复核（`output/placement_validation/diagnostics/20261215_multistage_v2_retreat/replay_v1_records.json`）

### 2026-12-15 V2 第一轮右侧红盒

14:43:35 开始，P5 交接开度 52.5 mm。ACT-1 发出 243 拍命令，编号 0～242。第 243 拍的实测 TCP 距最近示教位置 24.81 mm，时间集成后的候选目标为 (352.25, 243.06, 175.55) mm，距最近示教位置 25.08 mm，超过搬运阶段的 25 mm 范围。该目标未下发。已确认六轴原位保持，末帧红盒仍在夹爪内，开度 52.4 mm。未松爪、退爪或推盒。

实测路径距离从第 100 拍的 4.85 mm 增至第 200 拍的 18.71 mm。在实测 Y 约 239 mm 时，V2 的 X 为 353.44 mm，前两次 V1 分别为 319.12、321.23 mm。仅用最后 1、8、16 或 32 个动作块重新计算第 243 拍，候选目标距离仍均大于 25 mm。本轮未调整保护或自动续测。

结果（`output/placement_validation/20261215_144335_act-relative_1794819d/result.json`） · 双相机视频（`output/placement_validation/20261215_144335_act-relative_1794819d/cameras.mp4`） · 末帧（`output/placement_validation/20261215_144335_act-relative_1794819d/last_observation.jpg`） · 停止拍复核（`output/placement_validation/20261215_144335_act-relative_1794819d/carry_analysis.json`） · 三轮对比（`output/placement_validation/20261215_144335_act-relative_1794819d/carry_compare.json`）

### V2 首轮后的原始输出核验

后续 V2 将到单条示教路径的最近距离记入 `multistage.max_path_distance_mm`。偏离曲线不再直接中止或修正动作。各段仍按参考点的 XYZ 极值及原有对应边距检查三个轴的外界，局部姿态检查保留。这样允许到达原来管状范围之外的点，外界本身不能验证区域内所有点的碰撞净空。V1 保持原来的路径检查。首轮后只做了离线复核。

新多阶段记录使用 SQLite 版本 4。原有 `ticks.chunk_f32` 保存整块网络输出，`native_act` 在任何专用修正之前保存阶段和 ACT 时间平均目标，`tcp_targets` 保存控制器产生的 TCP 目标。收到停止保持确认后，自动导出两张表。也可以用以下命令从历史记录重建时间平均。导出只读数据库，不连接机械臂。

```bash
PYTHONPATH="$PWD/src:$PWD/..:$PWD/../../pyAgxArm" ../../.venv/bin/python \
  scripts/export_multistage_act.py output/placement_validation/20261215_144335_act-relative_1794819d
```

- act_chunks.csv（`output/placement_validation/20261215_144335_act-relative_1794819d/act_chunks.csv`） 每行是一拍查询的一个预测步。前七个动作量是基座相对位移、工具系旋转向量、绝对开度，单位为米和弧度。其后附该次实测锚点还原的绝对位姿与开度。
- act_outputs.csv（`output/placement_validation/20261215_144335_act-relative_1794819d/act_outputs.csv`） 并排提供实测反馈、网络第一步、标准 ACT 时间平均、控制器目标和下发关节目标经正解得到的 TCP。未下发列留空。夹爪二值化、交接平滑和推送 Y 换算只影响控制器及后续列。

首轮第 243 拍的 50 步预测由实测锚点一次性解码，最后一步为 (339.90, 286.39, 144.45) mm，开度 49.63 mm。逐拍离线复核（`output/placement_validation/20261215_144335_act-relative_1794819d/v2_offline_check.json`）复现了已下发的 243 拍，第 243 拍也通过了新的候选检查。中止后的观测不存在，不能从这一个动作块推断完整闭环结果。

### 2026-12-15 V2 第二轮与阶段交接复核

第二轮真机（`output/placement_validation/20261215_150019_act-relative_68ad7dc0/result.json`）在第 547 拍读到 Z 109.65 mm，触发最低高度检查。六轴保持已确认。只运行了 ACT-1，未松爪。第 433 拍最接近参考松爪高度，实测 TCP 相对拟合松爪点偏移 (+34.92, +9.63, −0.01) mm。547 次查询中最新动作块的第一步开度最大 50.45 mm，未触发 70 mm 请求。动作块内未来步预测张开，与当拍请求张开是两个不同事件。逐拍证据（`output/placement_validation/20261215_150019_act-relative_68ad7dc0/compare_release.json`）

#### 训练与执行边界

| 交接 | 运行时观测 | 尚未直接确认的事实 |
|---|---|---|
| P3 → P4 | 夹爪使能、无故障、关节就绪，且已停留至少 0.5 秒 | 夹爪是否已夹住盒子。持盒开度检查在 P5 |
| P5 → ACT-1 | 末端位姿到位、关节静止、开度 52～57.5 mm | 持盒依据为开度，未做独立视觉确认 |
| ACT-1 内松爪 | 最新预测第一步开度 ≥70 mm，实测和候选 Y、Z 在支撑条件内 | X 对齐、实际接触。松爪不会切模型 |
| ACT-1 → ACT-2 | 观察到开度 ≥87 mm，当前仍 ≥80 mm 且退至 Y ≤207.86 mm | 盒子已留在桌面的位置和姿态 |
| ACT-2 → ACT-3 | 曾收至 ≤10 mm，当前 35～45 mm 且 Y ≥231.81 mm | 推面和盒子的相对位姿、实际接触 |
| ACT-3 → done | 前进 ≥70 mm、从峰值撤回 ≥15 mm、最近 16 拍 XYZ 各轴极差 ≤2 mm | 盒子是否到位。真机结果标记为 withdrawal_complete |

[训练](../training/train_multistage.py)根据逐条示教的事件切片后在段内生成 50 步动作块，越界标签用掩码排除。ACT-1 包含松爪及张开后退，ACT-2 从首条收爪指令开始，ACT-3 包含推送和撤手。前两个模型从顶视图中读取目标框，第三个还输入相对终点和回撤进度。[运行调度](../src/tube_box_transfer/policy/live.py)先用实测反馈更新[状态机](../src/tube_box_transfer/policy/multistage.py)，切换时清空 plans，再查询新模型并按阶段标签验收响应。推盒前 8 拍从上一拍的控制目标位置平滑衔接，未继续使用旧块的未来预测。超时会中止。16 拍用于观察停稳，8 拍用于平滑，两者都不按时强制进入下一阶段。

#### 离线检查

- 50 条示教（`output/placement_validation/diagnostics/20261215_multistage_v2_retreat/audit_handoffs.json`）中，45 条训练、5 条验证。每段开头重复首个观测 60 拍后，全部在相同的原始观测处切换。相对训练窗口起点，ACT-2 提前 21～24 拍，TCP 位置差 1.17～2.22 mm。ACT-3 提前 25～33 拍，位置差 0.36～1.24 mm。两处均可能在尚有小幅移动时接管。
- 原始 D455 录像（`output/placement_validation/diagnostics/20261215_multistage_v2_retreat/audit_box_observations.json`）按时间戳取交接前最近的有效帧。三处均可提取单个桌面盒盖。字段为盒心减目标中心的像素差。进入推盒时，两轴绝对误差中位数分别为 85.09、0.99 px，撤手结束时为 0.33、0.38 px。示教目标框取自最终放置画面，这项检查只说明观测可用，不能估算模型真机成功率。
- [回归测试](../test/test_multistage_live.py)覆盖不同等待长度及两次交接前注入 49 个无效历史块的情况。验证新模型查询前队列已清空，首拍时间集成仅含新块。现场调度测试 16 项、训练测试 11 项全部通过。
- 复核脚本为 audit_handoffs.py（`output/placement_validation/diagnostics/20261215_multistage_v2_retreat/audit_handoffs.py`） 和 audit_box_observations.py（`output/placement_validation/diagnostics/20261215_multistage_v2_retreat/audit_box_observations.py`）。在训练环境中将项目 src、training 和仓库 pyAgxArm 加入 PYTHONPATH，按顺序运行。未修改控制参数或权重，未启动真机。
