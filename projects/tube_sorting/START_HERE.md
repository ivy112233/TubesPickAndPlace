# 单管分拣操作指南

[工作站首页](../../README.md) · [单管源码与文档](README.md) · [更新 PPO 权重](#更新-ppo-权重)

从仓库根目录进入单管分拣项目，后续命令都在这里执行。启动脚本自动调用仓库根目录的 `.venv/bin/python`，无需手动切换 Python 环境。

```bash
cd projects/tube_sorting
```

两个界面默认离线。没有图形桌面时，可直接执行下方的模型自检。

| 方法 | 打开界面 | 默认行为 |
| --- | --- | --- |
| [视觉伺服](visual_servo/README.md) | `./scripts/run_visual_servo.sh` | 模拟演示双观察位、选孔和扫码流程 |
| [Grid02 直指版 PPO](ppo/README.md) | `./scripts/run_ppo.sh` | 运行固定样例的模型自检 |

## 视觉伺服

默认跟踪方式为 LK 光流。需要 TAPIR 时可运行 `./scripts/run_visual_servo.sh --tracking-method tapir`。TAPIR 需要本地模型 `models/causal_bootstapir_checkpoint.pt`。操作说明见 [双观察位、扫码与库存](docs/gui_episodes.md)。

实机入口为 `./scripts/run_visual_servo.sh --physical`。该参数预选实机后端，操作员在界面点击开始后才执行任务。使用前需按工位配置核验机械臂、相机、夹持状态、路径净空和急停。两套方法不能同时占用实机。

## 启动 Grid02 直指版 GUI

实机使用本轮观测，详见 [Grid02 实机流程](#grid02-实机流程)。

默认打开离线界面。点击“开始模型自检”即可用 AG4 → BE4 的 886 组固定样例核对模型输出。也可以直接在终端自检。

```bash
../../scripts/python.sh V4 -m ppo model
```

原权重应复现历史输出。新权重允许输出不同，程序会报告最大差值。自检通过只说明模型能处理这些输入，不代表抓放轨迹已经验证。每次自检的结果保存在 `experiments/ppo/<时间>_model/complete.json`。

## 更新 PPO 权重

1. 停止工作站并关闭 GUI。只使用来源可信、符合 [Grid02 模型接口](ppo/README.md#模型接口) 的 TorchScript 文件。
2. 将下方路径换成新权重文件的实际路径。绝对路径或相对于当前目录的路径都可以。

   ```bash
   ./scripts/update_weights.sh "/绝对路径/actor.pt"
   ```

3. 安装器先检查模型接口和 886 组样例。通过后**覆盖当前权重** `ppo/weights/actor.pt`，自动更新 `actor.sha256`，不保留旧版本。无需手动改名、编辑校验文件或复制项目。
4. 不带参数运行下方命令，只读核对当前权重和接口。重新打开 GUI 运行模型自检，记录新权重的输出差异。

   ```bash
   ./scripts/update_weights.sh
   ```

## Grid02 实机流程

先核对 [Grid02 配置](config/grid02.json) 中的相机、手眼、架体、示教对准和试管总长。当前管长按约 45–46 mm 估算。请在实机抓放前实测确认，尤其检查最长试管及持管时的目标孔对准。旧录制只用于离线诊断，无需恢复。

**实机窗口启动后可能立即调爪和移动机械臂。** 仅在工位已核验、确认空爪、双架开盖、路径净空、人员隔离、急停可用后，按 [实机操作说明](ppo/README.md#图形界面) 启动。

```bash
./scripts/run_ppo.sh --physical
```

- 启动先核对工位配置和权重校验值，将空爪调至 10 mm，按需回到观察位 3，刷新双架库存，加载 PPO 后等待选孔。
- 选择 A 架有管孔和 B 架空孔。**移动试管或试管架后必须手动刷新库存**，点击开始会复用最近一次定位和库存。
- 点击“开始抓放并按压”后，现场路径检查通过即执行，**没有二次确认**。只抓取模式需要现场接管。
- Grid02 真机记录见 `output/ppo/`，自检见 `experiments/ppo/`，旧记录仍在 `ppo/runs/`，其他版本的历史记录见 `output/ppo_history/`。中止处理见 [中止与复查](ppo/README.md#中止与复查)。

## 其他入口

根目录的 [run_v4.sh](../../scripts/run_v4.sh) 仍可使用。无参数或带 `--grid02` 时打开 PPO，带 `--legacy` 时打开视觉伺服。日常操作直接用上表的两个脚本即可。

下面是独立槽位任务的命令行帮助和离线模拟。这里的 `V4` 是环境参数。

```bash
../../scripts/python.sh V4 scripts/v4.py --help
../../scripts/python.sh V4 scripts/v4.py simulate --source E3 --target C4
```
