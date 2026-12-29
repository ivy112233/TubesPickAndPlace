# B 臂 · 试管盒搬运

[工作站首页](../../README.md) · [示教](docs/teaching.md) · [示范采集](docs/demonstrations.md) · [训练](training/README.md) · [ACT 版本索引](docs/act_versions.md)

从仓库根目录执行一次 `cd projects/box_transfer`。先用 `./box-arm --help` 查看可用命令。直接运行 `./box-arm` 会进入设备选择或示教流程。下文标有 `--execute` 的命令会进入实机流程。

| 任务 | 入口 | 说明 |
| --- | --- | --- |
| 盒座取盒至交接点 P5 | `./box-arm pick` | [路径与交接](docs/skills.md) |
| 白桌放盒 | `./box-arm validate` | [放置验证](docs/placement_validation.md) |
| 白桌取回至 P5 | `./box-arm validate-pick` | [取盒验证](docs/pick_validation.md) |
| 配对采集 | `./box-arm cycle --panel` | [离线预览与分组采集](docs/box_cycle_50.md) |

[box-arm](box-arm) 的采集和验证子命令使用仓库根目录的 `.venv/`。部分采集模式还会加载 ROS 和本机 Conda 环境。训练环境见[训练说明](training/README.md)。数据集、训练权重和报告按本机路径列出，需单独准备。

两个单次验证入口均可选 `--policy roll-jepa`（E0）、`--policy roll-jepa-e2`（事件加权 E2）或 `--policy roll-jepa-e3-c`（按运动转折调节历史梯度的 E3-C）。[放盒](docs/placement_validation.md#roll-jepa-白桌放盒)和[取盒](docs/pick_validation.md#roll-jepa-取盒)分别加载各自 50 条示范的全量权重。用 `./box-arm replay-roll-jepa --version e3-c --trial 27` 离线回放两项任务，不连接设备。回放省略版本时使用 E0。切回 ACT 请在上次验证结束后重新选择策略。

## 验证前核对搬运臂

`validate` 和 `validate-pick` 在真机模式下按[工作站适配器清单](../tube_sorting/config/can_adapters.yaml)的 `box_transfer` 序列号选择搬运臂 B，忽略遥操配置里记录的接口名。用下面的只读命令检查接口归属和状态。

```bash
python3 ../tube_sorting/common/hardware/can_binding.py
```

目前 B 臂适配器序列号是 `002B002F4648571020303731`。确认 USB-CAN 到机械臂的实体接线与角色一致，尤其是在重新插线后。仅当 B 臂接口未启用时，用 `./box-arm can <本次查到的接口名>` 激活。程序要求唯一匹配、`UP`、`ERROR-ACTIVE` 和 1 Mbit/s。识别失败会中止，不会激活接口或切换到另一个 CAN。

连接前后会复核 USB 序列号、接口名、接口索引及总线状态，并检查 SDK 实际发送套接字。发送控制和保持指令前再次读取接口索引及 USB 序列号。若身份无法确认，程序会拒绝写入，包括保持指令。此时不能假定机械臂已停稳，请按现场安全流程处理。运行目录中的 `config_snapshot.json` 和 `result.json` 记录本次绑定。

## 放盒与取盒验证日志

`validate` 和 `validate-pick` 使用 [common.diagnostics](../common/diagnostics/terminal_logging.py) 的 `tube_box_transfer` 日志，格式为 `时间 | 文件名 [行号] | 级别 | 消息`。交互终端按级别着色，每轮记录目录中的 `console.log` 保存去色文本。预检和模型预热发生在创建本轮记录之前，可在终端查看。放盒视频在退出本轮记录后合成，导出结果也在终端显示。

| 级别 | 主要内容 |
| --- | --- |
| DEBUG | 盒座取盒时 P4、P5 的实测 TCP、位置与姿态误差 |
| INFO | 模型就绪、目标框、阶段切换、到位或撤手判定、保持确认 |
| WARNING | 选框无效、画面延迟取消确认、人工停止、放盒达到策略时限 |
| ERROR | 验证异常、CAN 身份校验失败、保持未确认、导出失败 |

复盘时先看验证结束行的策略、`outcome` 和原位保持状态，再核对 `result.json` 中的 `hold.confirmed`。放盒撤手摘要记录 TCP 在基座 Y 轴上的推进与撤回距离，盒子实际位移需看录像。取盒 P5 摘要记录触发时的 XYZ 距离及姿态误差。两个摘要都在退出控制后输出，定位录像请使用触发拍号和 30 Hz 帧率。逐拍动作和图像仍保存在原有 CSV 和 SQLite 中。

## 文件位置

- `src/tube_box_transfer/` 存放设备接口、感知和搬运流程，`scripts/` 存放操作入口。
- `config/` 存放运行配置，`data/` 存放盒体几何和工位标定。
- `training/` 存放训练代码，`datasets/` 存放本地数据集，`models/` 存放部署模型及版本清单。
- `output/place_on_table/` 和 `output/pick_from_table/` 分别按次保存放盒、取盒真机验证。回基座的 `place_in_fixture/` 和完整流程的 `full_cycle/` 先预留。`box-arm cycle` 仍是采集入口。
- `experiments/` 用于新规划和离线实验，`test/` 存放离线测试。已有 `output/placement_policies/` 和 `output/pick_policies/` 中的权重仍由验证程序读取。

## 示教与任务接口

[坐标与单位](docs/frames.md)说明基座、工具和相机的关系。运行 `python3 scripts/teach_points.py` 打开离线示教与回放窗口。真机连接、坐标和退出行为见 [示教说明](docs/teaching.md)。四个子任务与两条工作流见 [接口说明](docs/skills.md)，采集策略示范见 [示范约定](docs/demonstrations.md)。已接受的标定放在 data/calibration，示教点位放在 data/teaching，新结果的分类见[运行结果](../../README.md#运行结果)。

## 基座抓盒

在本目录运行 `./box-arm pick` 预览本次双点示教生成的 P0～P5 轨迹。夹爪空载、到 P0 的关节运动路径和后续直线路径畅通时，用 `./box-arm pick --execute` 执行。取盒脚本通过 pyAgxArm 直连已激活的 CAN 接口。运行前按工位配置核对 B 臂对应的接口。到 P0 用 10% MoveJ，到 P1、P2、P4 和公共交接点 P5 按 EAIK 直线路径执行。默认取右侧盒。右侧默认后退 100 mm，左侧用 `./box-arm pick --side left --execute`，默认后退 95 mm。点位定义、夹持反馈与模块交接见 [基座取盒说明](docs/skills.md#固定盒座取盒)。

## 从 P5 开始专家采集

运行 `./box-arm expert` 预检抓盒、桌缘放置和 70 mm 推盒路径。实机参数、自动起停和 D455 训练框见[专家采集说明](docs/demonstrations.md#专家从-p5-自动采集)。

## 白桌取盒到 P5

[取盒模型真机验证](docs/pick_validation.md)使用 `./box-arm validate-pick --policy v8c --check-cameras` 检查双相机、模型与逆解。指定 `--policy act` 切换到普通相对 TCP ACT。现场启动运动时改用 `--execute`，机械臂直接 MoveJ 到统一起点，停稳后再用 D455 识别。E2 和 E3-C 默认手选盒子或蓝区内的盒心，其他策略默认自动识别，可用 `--target-selection click` 或 `auto` 切换。核对绿框与净空后按 Enter 放行单次取盒，空格或 Esc 请求停止。

取盒验证从 B 臂接管后停稳的实际位置直接 MoveJ 到取盒起点，无需匹配预设姿态或先回零。可选的 `./box-arm validate-pick --check-start` 只读预检当前姿态到取盒起点的桌面净空。

本机的 V8-C 第二阶段 XYZ 纠偏对比（`output/pick_policies/20261224_pick50/v8c_xyz/README.md`）。运行 `./box-arm validate-pick --policy v8c-xyz` 可用录像离线预检。默认策略仍为原版 `v8c`。

[50 组配对采集](docs/box_cycle_50.md#常驻采集面板)使用 `./box-arm cycle --execute` 打开常驻面板，选编号并核对颜色、重量后逐组启动。用 `./box-arm cycle --panel` 离线预览，或 `./box-arm cycle --trial 1` 单独预检。

只采集白桌取盒时，用 `./box-arm cycle --pick-only datasets/place_on_table/<来源示范>` 复用已有七点示教做离线预检。机械臂需在该次放盒的撤手终点，盒子仍在原落点。执行时加 `--execute`。持盒到固定 P5 停稳后结束，不松爪、不回座。另有独立示教入口 `./box-arm table-pick`。详见[白桌取盒说明](docs/demonstrations.md#任务-2--从白桌取盒到-p5)。

需要先从盒座取盒并放到白桌，再从白桌取回 P5 时，使用 `./box-arm cycle`。配对和 `cycle --pick-only` 都先从撤手位抬升并移到[统一取盒录制起点](docs/demonstrations.md#统一取盒录制起点)，停稳后录下从前往推盒到持盒抵达 P5 的全过程。详见[配对采集与七点示教](docs/demonstrations.md#配对采集与七点示教)。

## 白桌放盒与模型验证

多阶段 ACT 的训练与切换逻辑见 [V3 子目标实验](docs/multistage_subgoal_transition.md) 和 [V4 训练与复现](docs/multistage_v4_training.md)。这里的版本号属于 B 臂放盒实验。

双相机白桌放盒的 ACT、Diffusion Policy 权重、逐帧目标框核验和离线推理入口见[放置策略训练说明](training/README.md#本机正式-50-条放置训练)。

四种动作表示的八组权重和两处方框的离线回放对照见八配置实验结果（`output/placement_policies/action_matrix/README.md`）。

真机验证从固定盒座抓取至 P5，再用指定 D455 目标框驱动 ACT 或 DP。运行 `./box-arm validate --policy dp --execute` 或将 `dp` 换成 `act`。框选、双相机预览、停止及验证记录见[真机验证说明](docs/placement_validation.md)。
