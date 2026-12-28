---
name: repo-organize
description: 规划或执行 TubesPickAndPlace 的仓库整理，包括目录与命名规范、归档、移动、重命名、清理和删除。区分只读审查、路径调整与明确授权的删除。
---

# 仓库规范、整理与删除

## 一、项目文件夹结构

### 1.1 仓库根目录

先按用途确定归属。单个子项目使用的内容放在该子项目内，工作站级入口和跨项目数据放在根目录。下图列出当前主要目录和入口文件，省略 Git 内部文件和缓存。

```text
TubesPickAndPlace/
├── README.md                  工作站概览、子项目索引和常用入口
├── START_HERE.txt             操作人员的启动步骤与注意事项
├── projects/                  子项目源码、配置和各自的运行资料
│   ├── tube_sorting/          A 臂单管抓取、分拣与插放
│   ├── box_transfer/          B 臂整盒搬运、示范采集与策略训练
│   ├── teleop/                Quest 遥操作、ROS 2 驱动与多相机录像
│   ├── piperx_teach/          PiPER-X 手动示教与双相机采集
│   └── common/                多个子项目共用的 Python 模块
├── scripts/                   工作站启动、环境选择与跨项目录制入口
├── datasets/                  工作站级原始采集和跨项目交付数据
│   ├── real_station/          按次保存 A、B 臂真机录制
│   └── sim_handoff_20261216/  已交付的仿真数据批次
├── models/                    预留给跨项目模型，单管模型放在子项目内
├── pyAgxArm/                  机械臂 SDK 源码、资源、文档与测试
├── .agents/skills/            项目级技能，每个技能一个目录
├── .maintenance/              历史迁移脚本、核对清单与维护记录
└── .venv/                     仓库本地 Python 环境
```

根目录的 `.gitignore` 和 `.gitattributes` 分别控制忽略规则与文件属性。`.pytest_cache/`、`__pycache__/` 由工具生成，不放手写代码或实验记录。

### 1.2 子项目内的文件去向

以 `tube_sorting/` 和 `box_transfer/` 为例。按需使用已有目录，不为凑齐结构创建空目录。新增内容先读所在子项目的 `AGENTS.md` 和 `README.md`。

| 目录 | 放什么 | 归类示例 |
| --- | --- | --- |
| `src/` | 可导入的业务实现、硬件接口、感知和控制逻辑 | `tube_box_transfer/`、`oculus_reader/` |
| `scripts/` | 面向操作者的命令入口、标定与诊断工具 | `teach_points.py`、`calibrate_gripper_zero.py` |
| `test/` | 自动化测试、测试夹具与小型离线样本 | `test_box_cycle.py`、`fixtures/` |
| `config/` | 人工选择或调整的运行参数、工位配置与模板 | `run_profile.yaml`、`box_cycle.json` |
| `data/` | 运行时读取或维护的现场数据 | 标定结果、示教点位、几何参数、库存 |
| `datasets/` | 按任务或批次管理、供训练和回放的样本 | `box_transfer/datasets/place_on_table/` |
| `training/` | 训练、特征处理和评估代码 | `box_transfer/training/` 下的训练脚本 |
| `models/` | 独立管理的部署权重及版本清单 | 已选定的模型与对应说明 |
| `output/` | 按任务或方法保存真机运行，每轮独立建目录 | 日志、配置快照、关键点、动作反馈和结果 |
| `experiments/` | 新离线实验与训练产物 | 模拟、回放、自检、诊断图、训练检查点和评估报告 |
| `docs/` | 长期维护的流程说明、设计记录与配图 | `handeye_calibration.md`、`figures/` |

例如，标定工具放在 `scripts/`，一次标定的原图和误差报告留在 `output/`，经确认并供运行读取的参数放在 `data/calibration/`。若程序已引用固定路径，保留该路径，单独评估迁移影响。

### 1.3 专用布局

- **单管分拣**。`ppo/` 统一存放 Grid02 直指版 GUI、策略适配、离线测试和运行说明。TAPIR 检查点位于 `models/causal_bootstapir_checkpoint.pt`。PPO 保持一套代码，使用 `ppo/weights/actor.pt` 和自动生成的校验文件更新同接口权重。新真机结果分到 `output/ppo/`、`output/visual_servo/`，离线结果分到 `experiments/ppo/`、`experiments/tests/`。保护 `ppo/calibration/`、`ppo/reference/`、`ppo/validation/` 和 `ppo/runs/`，删除数据前先查清模型之外的视觉配准和实机校验依赖。`visual_servo/` 存放视觉伺服界面与控制流程。`common/` 存放单管分拣共用的硬件、标定、感知、运动学和工位配置，与跨项目的 `projects/common/` 分开。直接通过 `tube_sorting.common` 和 `tube_sorting.visual_servo` 导入实际目录中的代码。两个启动入口为 `scripts/run_visual_servo.sh` 和 `scripts/run_ppo.sh`。`results/slot_approach/` 存放历史接近动作记录，`场景修改/` 存放基座 CAD 和标记图。
- **整盒搬运**。`box-arm` 是统一命令入口。真机按任务写入 `output/place_on_table/`、`output/pick_from_table/`，另预留 `output/place_in_fixture/` 和 `output/full_cycle/`。新训练结果优先写入 `experiments/`。保留已由验证流程引用的历史权重路径。
- **遥操作**。`src/` 下的 `oculus_reader/` 负责头显输入，`agx_arm_ros/` 负责驱动与机器人描述，`piper_policy_bridge/` 负责策略指令桥接。`img/` 放说明图片，`recordings/` 放录像。`build/`、`install/`、`log/` 分别存放构建产物、安装产物和日志。
- **手动示教**。入口与 Python 模块沿用当前平铺布局。`sessions/` 保存各工位的示教记录，`validation/` 包含验证工具和结果，`vendor/` 与 `wheelhouse/` 存放本机离线依赖包，不随 Git 分发。
- **公共模块**。`geometry/` 管理坐标变换，`kinematics/` 管理运动学，`trajectory/` 管理轨迹规划，`diagnostics/` 管理错误和日志。工位专用参数留在所属子项目。

## 二、命名规范

### 2.1 通用规则

- 新建目录和普通文件优先使用小写英文、数字和下划线（`snake_case`）。名称说明对象与用途，避免空格、无意义编号和 `new`、`final_final`、`temp2` 等相对描述。文档标题和正文可用中文。
- 同一概念沿用同一术语。例如，单管分拣统一用 `tube_sorting`，整盒搬运用 `box_transfer`。路径已说明所属项目时，文件名无需重复整个项目名。
- 保留工具约定、上游名称、硬件标识和既有接口，如 `README.md`、`AGENTS.md`、`SKILL.md`、`pyAgxArm`、`box-arm`、`V4`。技能目录与其 `name` 一致，使用小写连字符，如 `repo-organize/`。
- 以下约定用于新增内容和明确要求的更名。不要仅因旧名称不符合新约定而批量改名。

### 2.2 按文件类型命名

| 类型 | 命名方法 | 示例 |
| --- | --- | --- |
| 功能目录 | 用名词或名词短语概括一类内容 | `calibration/`、`pick_validation/` |
| Python 模块 | 用名词描述职责，省略运行方式 | `motion_profile.py`、`station_capture.py` |
| 可执行脚本 | 用“动词_对象[_限定条件]”，扩展名对应脚本语言 | `collect_episode.py`、`validate_placement.py`、`run_v4.sh` |
| 自动化测试 | `test_<模块或行为>.py`，区别于手动诊断和实机操作入口 | `test_box_cycle.py`、`test_gripper_off.py` |
| ROS 2 启动文件 | `<任务>_<设备或模式>.launch.py` | `teleop_single_piper_x.launch.py` |
| 长期维护的文档 | 目录概览用 `README.md`，专题用 `<主题>.md`，脚本专用说明可与脚本同名 | `handeye_calibration.md`、`record_real.md` |
| 配置文件 | `<对象>[_用途或变体].yaml` 或 `.json`，沿用加载器支持的格式 | `run_profile.yaml`、`placement_template.json` |
| 报告与配图 | 用主题和内容区分，独立快照可加日期 | `pick_validation_20261225.md`、`grasp_offset_mm.png` |

脚本动词按行为选用。启动用 `run`，采集用 `capture` 或 `collect`，标定用 `calibrate`，回放用 `replay`，验证用 `validate`，导出用 `export`。涉及真机动作的手动工具避免使用会被 pytest 自动收集的 `test_*.py` 或 `*_test.py`。

### 2.3 日期、版本和实验记录

- 日期使用 `YYYYMMDD`。长期更新的文档保持稳定名称，只有对应特定批次或时间点的快照加日期。
- 新增独立实验目录可用 `<任务>_YYYYMMDD_HHMMSS`，例如 `pick_validation_20261225_143005/`。同秒多次运行时追加微秒或序号。批次目录已包含时间时，内部文件可用 `metrics.json`、`summary.md` 等稳定名称。
- 既有采集和回放程序沿用原格式。例如 `datasets/real_station/` 使用北京时间、微秒、机械臂编号和任务名，如 `20261216_214937_176955_B_placement_validation/`。保留原有时区标记、批次号和文件对应关系。
- 仅在需要并存或复现实验时使用版本标识，如 `placement_v3a.json`。模型由加载器按固定文件名读取时，在上级目录或清单记录版本，保留 `actor.pt` 等约定名称。

## 三、根据请求选择操作

- **规划或审查**。询问“怎么放”“哪些能删”时，只列出现状、建议位置或候选项、理由和风险。
- **整理或归档**。按要求移动、重命名并更新受影响的引用。笼统的“整理一下”不包含删除或覆盖。
- **删除或清理**。按下方删除规则核实目标。明确授权过的范围直接处理，范围不清的部分只列候选并说明需要确认的事项。

## 四、移动与归档

1. 对照工作区和暂存区，识别已有的修改、删除和迁移。检查目标是否已存在，避免覆盖或把既有变更算作本次操作。
2. 核查导入、启动脚本、配置、文档、动态拼接路径和符号链接。源码与项目目录只保留真实文件和目录，不创建符号链接或重复副本。`V4` 仅为启动参数或历史版本名。旧标定记录的路径在读取时解析，保留原始记录及其哈希。
3. 按原路径和目标路径执行移动。同步修正当前入口的引用，保留历史运行记录原文。不重新执行 `.maintenance/` 下的一次性迁移脚本。

## 五、删除规则

- 对照 `git status --short --untracked-files=all -- <路径>` 和 `git check-ignore -v -- <路径>`，并检查实际目录内容。被忽略的目录可能包含测试、诊断源码、数据和模型。未搜到引用也不足以证明文件无用。
- 清缓存时限定在请求范围内可再生的内容，例如 `__pycache__/` 和 `.pytest_cache/`。默认保留标定、示教、原始录制、数据集、权重、库存与扫码数据库、历史结果和迁移记录。明确要求删除这些资料时，先核对具体对象、影响和可恢复性。
- 执行前复核准确路径、父目录、链接指向和本地变更。删除链接时只处理链接本身，避免沿链接递归清除目标。遇到超出授权的文件、意外修改或不明确的边界，保留相应对象。不要用全仓强制清理或重置替代逐项处理。

## 六、验收

检查变更前后的路径和 Git 状态，查找失效引用，必要时离线验证相关入口。分别说明已移动、已删除和保留的内容及原因，区分实际执行结果与建议。
