# 白桌放盒示范训练

[整盒搬运首页](../README.md) · 本页命令默认从 `projects/box_transfer/` 执行。实验权重、数据和报告的路径相对于该目录，需在保存了对应批次的工作站上查看。

[Roll-JEPA 轻量抓放实验](roll_jepa/README.md)沿用 ACT 的两份 50 条清单，分别训练白桌放盒、取盒。包含离线回放、三种子对照和两份全量权重。下方批量导出命令不用于这项实验。

采集使用 `./box-arm expert --execute`。每条成功示范保存双路 RGB、六轴关节反馈、夹爪开度、专家实际下发的目标、时间戳和 D455 目标框。以下导出同时供 ACT 和 Diffusion Policy 使用。导出在采集结束后离线运行。

```bash
export BOX_TRAIN="$PWD/training"
export PIPER_ACT_DATASET="$PWD/output/placement_training_v1"
$HOME/miniforge3/envs/umi_blackwell/bin/python training/export_placements.py datasets/place_on_table "$PIPER_ACT_DATASET"
```

目标目录须为新目录。导出器逐条检查放置结果、采集完成状态及目标框，读取 `datasets/place_on_table` 的直接子目录。回零发生在视频结束后。每条输出一个 `episode_N.hdf5`，保留原示范编号、采集时间轴和原图坐标下的目标框。

- 训练时间轴为 30 Hz，从首条专家指令与各观测流均可用时开始，截至盒子停稳帧与两路相机、反馈的共同有效终点。
- 每个观测使用该时刻或之前的最近真实帧和关节、夹爪反馈。动作取下一控制间隔结束时实际保持的绝对目标。六个关节的单位为弧度，第七维为夹爪总开度，单位为米。qvel 从对齐后的 qpos 后向差分得到，首行置零。
- RGB 尺寸为 320 × 240。导出器在每张 D455 当前观测上画同一个目标框，使用结束帧确定目标位置。腕部图为当前观测。部署时应从期望的放置位置提供同样的目标框，保持相机安装位置、裁剪及缩放一致。该标记监督示范实际到达的位置。
- 颜色和重量档随示范元数据保存。下述配置用双相机和实测关节、夹爪状态作为观测。两种方法都按整条示范切分训练和验证，并在训练集上计算归一化参数。

## ACT

在 [ACT 作者仓库](https://github.com/tonyzhaozh/act) 的 `742c753` 版本和该项目的 Python 环境中运行。补丁为 Piper 任务接入单臂 7 维、已对齐的实机时间戳和不同长度的示范。安装时按作者说明将 detr 加入 Python 环境。以下命令从 ACT 仓库根目录运行，沿用上面两项环境变量。

```bash
git apply "$BOX_TRAIN/act_piper7.patch"
python imitate_episodes.py --task_name piper_table --policy_class ACT --ckpt_dir ckpts/piper_table \
  --chunk_size 50 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200 \
  --batch_size 4 --seed 42 --num_epochs 2000 --lr 1e-5
```

## Diffusion Policy

使用 [Diffusion Policy 作者仓库](https://github.com/real-stanford/diffusion_policy) 的 `5ba07ac` 版本及其训练环境。从作者仓库根目录运行，沿用上面的环境变量。配置接入图像条件 U-Net，观测历史 2 帧，预测长度 16 步，输出 7 维关节与夹爪目标。空白边界按本条示范的首末帧填充。相机输入完整保留目标区。

```bash
cp "$BOX_TRAIN/piper_table.yaml" diffusion_policy/config/task/
export PYTHONPATH="$BOX_TRAIN:$PWD:${PYTHONPATH:-}"
python train.py --config-name=train_diffusion_unet_image_workspace task=piper_table \
  policy.obs_encoder.crop_shape=null 'policy.obs_encoder.resize_shape=[120,160]' \
  checkpoint.topk.k=0 logging.mode=offline dataloader.batch_size=4 val_dataloader.batch_size=4
```

上面的批大小和训练轮数是作者训练入口的使用示例。本机正式运行的配置、权重和验证方式见下节。

## 本机正式 50 条放置训练

本次运行的目录为 `output/placement_policies/20261211_1412/`。其中 `sources.json` 映射正式编号、原始目录和排除记录，`marked_d455/` 是与原视频等长的逐帧绿框副本，`episodes/` 是双路同步 HDF5，`audit.json` 记录训练帧的逐条核验结果。`act/` 和 `dp/` 分别存放权重、训练曲线数据和重载验证结果。原始采集保存在 `datasets/place_on_table/`。

以下命令从本项目根目录运行。使用本机的 PyTorch CUDA 环境和两个作者仓库的固定版本。ACT 工作副本已应用本目录的 Piper 7 维补丁。在新机器准备依赖时，将上文注明版本的仓库克隆到对应缓存目录，并在 ACT 仓库中执行一次补丁命令。

```bash
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
UPSTREAM="$HOME/.cache/box_transfer"
export PYTHONPATH="$UPSTREAM/act:$UPSTREAM/act/detr:$UPSTREAM/diffusion_policy"
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
"$PY" training/audit_placements.py datasets/place_on_table "$RUN" source
"$PY" training/export_placements.py datasets/place_on_table "$RUN/episodes"
"$PY" training/audit_placements.py datasets/place_on_table "$RUN" export
"$PY" -u training/train_placement.py "$RUN" --steps 4000 --batch-size 16
"$PY" -u training/train_placement.py "$RUN" --policy dp --refine-dp --steps 8000 --batch-size 16
```

两种方法均使用当前目标框、实测状态和专家下发的绝对关节及夹爪目标。训练输入在 HDF5 的 320 × 240 图像基础上等比例缩为 160 × 120，保留完整视野。训练窗口先按轨迹等概率抽样，再按时间均匀抽样。编号 1、18、27、35、45 整条留作验证。所有归一化统计仅使用另外 45 条。

- ACT 使用作者的 ResNet-18、Transformer CVAE、掩码 L1 和 KL 损失，50 步动作块，KL 权重 10。离线推理将潜变量置零。
- DP 使用作者的双 ResNet-18 观测编码器、GroupNorm、FiLM 条件一维 U-Net 和 EMA 权重，观测 2 帧、预测 16 步、取当前起 8 步。U-Net 宽度为 256、512、1024，训练和验证采样均使用余弦噪声计划的 100 步 DDPM。
- 每 500 次参数更新评估一次。每条留出轨迹等间距评估 32 个起点，两种方法均对接下来 8 步计算误差。按各动作维除以训练集动作标准差（下限 0.01）后的平均绝对误差选择 `best.pt`。文件包含模型配置、权重、归一化统计、标注审计文件哈希与训练/验证编号。`verified.json` 来自重新加载该文件后的离线推理。

DP 第二阶段从第一阶段最佳 EMA 权重开始，以 2e-5 重新启动 AdamW、余弦学习率和 EMA，追加 8,000 步。权重及验证记录位于 `dp/refined/`。

### 离线读取一段预测

在完成上面的环境设置后，将 `RUN` 设为要读取的运行目录，以下示例输出第 1 条验证轨迹中间时刻的动作。输入使用当前及过去的观测，D455 绿框的位置在推理前给定。预测的前六维为弧度，第七维为夹爪总开度（米）。

```bash
export RUN
PYTHONPATH="$PWD/training:$PYTHONPATH" "$PY" - <<'PY'
import json
import os
from pathlib import Path
from train_placement import load_checkpoint, make_batch, predict, read_trial

root = Path(os.environ["RUN"])
record = next(r for r in json.loads((root / "audit.json").read_text())["episodes"] if r["trial"] == 1)
episode = read_trial(root / "episodes" / record["hdf5"])
for kind in ("act", "dp"):
    folder = root / ("dp/refined" if kind == "dp" else "act")
    policy, stats, _ = load_checkpoint(folder / "best.pt")
    batch = make_batch({1: episode}, [(1, len(episode["action"]) // 2)], kind)
    print(kind, predict(kind, policy, batch, stats)[0].cpu().numpy())
PY
```

若要单独复核目标框对输出的影响，运行 `"$PY" training/check_placement_goal.py "$RUN" datasets/place_on_table "$RUN/dp/refined/best.pt"`。程序在每条验证轨迹搬运前半段取 6 个时刻，从原始 D455 帧重建两种输入，其他观测和扩散噪声均相同。替换框取自留出集中框中心距离最远的另一条示范。各条结果写在权重旁的 `goal_check.json` 中。

## ACT 末端相对位姿对照

从 box_transfer 项目目录运行下面的命令。第一个路径提供原 50 条已标注 HDF5 和绝对关节角 ACT 基线，最后一个参数必须是新目录。

```bash
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/../../pyAgxArm:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr:$HOME/.cache/box_transfer/diffusion_policy"
~/miniforge3/envs/umi_blackwell/bin/python training/train_placement.py \
  output/placement_policies/20261211_1412 --policy act --steps 4000 --batch-size 16 \
  --relative-tcp-output "output/placement_policies/$(date +%Y%m%d_%H%M%S)_act_relative_tcp"
```

输入沿用原双路 RGB、实测关节角和总开度。每次查询用当前帧的实测六轴关节做正运动学得到 TCP 锚点，整块 50 步共用该锚点。各步目标来自原数据中下一控制间隔末持有的关节指令，经 Piper X SDK 正运动学及法兰到 TCP 偏移转换。前 3 维为目标减锚点的基座系位移（米），中间 3 维是锚点朝向到目标朝向的相对旋转向量（弧度，在锚点工具系表达），最后一维是专家下发的绝对夹爪开度（米）。位姿标签的归一化仅统计训练集动作块中有效的步，夹爪沿用原逐帧统计。训练入口核对基线 checkpoint 的审计哈希和试次划分。新版 checkpoint 在 `action_representation` 中标记 `relative_tcp`。

### 相对 TCP ACT 解码器输出层对照

七层训练结果与对照（`output/placement_policies/20261216_act_relative_tcp_7d/README.md`）使用上面的环境。原版返回全部解码层，动作头读取第一个结果。加 `--last-decoder` 后仍计算七层，只返回最后一层的归一化输出。权重配置写入 `decoder_readout="last"`，加载时自动恢复。原权重没有该字段，仍走原逻辑。复现时选择新目录。

```bash
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)_act_relative_tcp_7d"
"$PY" -u training/train_placement.py output/placement_policies/20261211_1412 \
  --policy act --steps 4000 --batch-size 16 --relative-tcp-output "$RUN" --last-decoder
"$PY" -u training/compare_decoder_readout.py "$RUN"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_decoder_readout.py
```

[对照脚本](compare_decoder_readout.py)读取原相对 TCP 基线、动作矩阵的校验值、原 HDF5 与阶段事件标签。按原规则比较前 8 步，补充完整动作块、时间集成后的阶段误差和逐层梯度。阶段标签只用于离线评价。

## 四种动作表示 × ACT / DP

统一入口为 `output/placement_policies/action_matrix/`。四个表示目录下各有 `act/` 和 `dp/`。绝对关节角的两组和相对末端位姿 ACT 通过相对符号链接复用原权重。所有配置共享 50 条 HDF5 数据，目标仅通过 D455 图上的绿框输入。夹爪均预测绝对开度。两种相对动作各自固定在本次查询的实测关节或 TCP，整个动作块共用该锚点。绝对末端位姿使用基座系 XYZ 和绕固定朝向 Rx(−90°) 的旋转向量编码。该固定朝向独立于实测姿态，使这 50 条轨迹中的连续旋转避开 ±π 跳变。

在项目根目录，用上文配置好的 CUDA 环境运行。训练脚本沿用绝对关节角基线的审计哈希和试次划分。ACT 训练 4,000 步。DP 训练 4,000 步后从本阶段最佳 EMA 权重细化 8,000 步。按留出集归一化误差选择权重，跨表示比较使用统一的 TCP 毫米尺度。

```bash
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/../../pyAgxArm:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr:$HOME/.cache/box_transfer/diffusion_policy"
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
"$PY" -u training/placement_matrix.py
"$PY" -u training/replay_placement_matrix.py
```

回放使用上框 `[121,178,219,271]`、下框 `[112,209,210,302]`，在同一帧上替换标记，同时保留腕部画面和关节反馈。原始录像的 D455 已带框，替换时只修复原框描边，再重画目标。原框重画后须与记录的策略输入逐像素一致。DP 使用真机入口相同的 DDIM 16 步，每一对输入共享 8 组噪声。每个时刻取 8 组预测的均值，再对时刻取中位数。ACT 确定性推理一次。

所有模型比较动作块第 8 步（30 Hz 下约 0.27 秒），用同一个 FK 转成基座系 TCP。两段放盒录像各抽取搬运前、中、后段各 10 帧，主动推送期取第 1020–1110 拍的 10 帧。历史停滞录像取第 1560–1740 拍的 13 帧。5 条留出示范使用专家事件分段，按正确框比较指令与专家动作。逐帧逐采样结果在 `action_matrix/replay/` 中。对录像状态进行离线推理可以衡量换框响应与前推意图，真实盒心落点和接触效果需要闭环观测。

## 相对末端 ACT 联合监督

本次实验独立保存在 `output/placement_policies/20261213_joint_goal_act/`。以八组对照中的相对末端 ACT 最佳权重为起点，复用原审计、归一化、整条示范划分和每条轨迹内均匀采样。输入仍为带绿色目标框的 D455、腕部 D435、实测关节和夹爪。训练时从每条示范提取两个标签。

- 绝对松爪位置是 `open` 时刻起第一条对齐指令的 TCP XYZ（基座系，米）。50 条示范的 Y、Z 几乎固定。
- 推盒行程是 `clear` 前一拍与 `push` 首拍之间的 TCP 指令 Y 差（米）。每条示范都检查事件顺序和专家计划一致性。

模型从 160 × 120 的 D455 图像中定位长绿色描边。可训练的线性目标头用 45 条训练示范首帧初始化，输出标准化松爪 XYZ 和推距。局部网络根据实测状态、ACT 动作和动作块时间索引，为每步预测 XY 偏置与目标响应系数。相对 X 取决于预测松爪 X，相对 Y 取决于预测推距。推理不读取事件标签、示范目标或外部框坐标。

全模型微调 4,000 步，批量 16，种子 42。ACT 学习率 3e−6，目标头 2e−4，局部网络 5e−4。损失为掩码动作 L1、10 倍 KL、松爪 XYZ 和推距各自的 Smooth L1，以及 0.15 倍的目标交换损失。交换损失在同一批次内替换目标头输出，固定局部特征，按专家该时间窗完成的剩余行程比例构造响应参考。剩余距离的分母下限为 40 mm。仅在松爪前监督 X 响应、在 push 到 clear 期间监督 Y 响应，其余阶段约束相应系数接近零。该比例是从原始轨迹推算的辅助监督。选权重沿用基线的 5 条留出示范动作归一化 MAE，每 500 步评估一次。

从项目根目录复播已训练权重。第一条推理命令核对第 8 步相对于旧版回放的差异，第二条按真机权重复算最多 50 个动作块对同一时刻的 TCP 位置均值。计算使用录像反馈，覆盖逆解和控制限幅之前的目标。

```bash
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/../../pyAgxArm:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr:$HOME/.cache/box_transfer/diffusion_policy"
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
"$PY" training/replay_joint_goal.py
"$PY" training/replay_joint_ensemble.py
```

重新训练时使用 `"$PY" training/joint_goal_act.py --run 新实验路径`，再用 `training/replay_joint_goal.py --run 新实验路径` 评估。训练要求输出位置下的 act 子目录尚未创建。

## 分阶段修正的相对末端 ACT

本轮权重在 `output/placement_policies/20261214_phase_goal_act/act/best.pt`。它是单模型，使用 `train_placement.load_checkpoint` 或 `placement_inference_worker.load_model("act-relative", path)` 加载。推理时直接返回 50 × 7 动作块，原有真机入口默认权重和时间集成方式保持不变。不要叠加松爪后切回原模型的双模型模式，否则推距修正会被绕过。

原始相对末端 ACT 的全部参数和缓冲区保持冻结，训练期间也处于评估模式。先将 50 条轨迹的观测逐帧送入 ACT，缓存零潜变量下的动作，训练和推理均使用这类动作。沿用 45 条训练、5 条验证的整轨迹划分。按 `stages.csv` 事件时间对齐每个动作块的每一步，末尾填充不参与损失。阶段分为搬运及下降、松爪、退出及收爪、调整及预张爪、接近及接触、推盒、撤手、等待。阶段头读取关节和夹爪状态、原始动作块特征、预测目标、距松爪高度和推盒起终点的距离。实测 YZ 由当前关节正解得到，接触 Y 为训练集示范推送起点的中位数。推理不读取专家事件。

- 只对从当前拍起连续且分类置信度至少 95% 的同阶段轨迹做修正。搬运时在距松爪高度大于 1.5 mm 的区间允许松爪 X 修正。推盒时在越过接触 Y 0.5 mm 后、预测剩余行程大于 5 mm 时允许推距 Y 修正。每步推距修正还要求后续 3 步连续确认为推盒，因此块末 3 步不修正 Y。
- 其余分量直接选原始 ACT 的值，偏置和增益同时关闭。`model(q, images, release=False, push=False)` 直接调用原 ACT。传入归一化关节状态和 RGB 图像，返回归一化动作。`model.outputs(q, images)` 的第 4 项包含 `raw`、`phase`、`confidence`、`mask`，其中 mask 的最后两维是 50 步和 X、Y 两个开关。
- 单独训练阶段分类头、视觉目标头和局部修正头。损失包含类别加权交叉熵、两项目标 Smooth L1、专家阶段掩码内的动作 L1 和 0.15 倍目标交换误差。批量 128，共 6,000 步，每 500 步用预测阶段评估全部留出帧。优先选跨阶段误修正步数最少的权重，再按 XYZ 逐轴平均绝对误差（毫米）与阶段错误率之和排序。验证集参与了边界参数调整和选权重。
- `act/verified.json` 的顶层沿用原 160 个起点前 8 步的口径，`full` 统计全部有效重叠动作块。`replay/summary.json` 是历史换框对照，`recordings/summary.json` 是 3 段近期录像的回放。位置集成使用原 50 拍加权平均。关闭推距修正后原 ACT 仍可能输出前推，网络没有独立的终点停止控制。

复现实验时从项目目录执行，RUN 指向新的实验目录。

```bash
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/../../pyAgxArm:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr:$HOME/.cache/box_transfer/diffusion_policy"
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)_phase_goal_act"
"$PY" -u training/phase_data.py --run "$RUN"
"$PY" -u training/train_phase_goal.py --run "$RUN"
"$PY" -u training/replay_joint_goal.py --run "$RUN"
"$PY" -u training/replay_phase_goal.py --run "$RUN"
```

## 模板化 ACT V2

[通用模块](template_act.py)用冻结 ACT、目标头、阶段头和残差头组成单模型。对于每个预测步，先按当前阶段筛选目标到动作轴的连接，再计算 `A + B + W @ G`。A 和 G 分别是标准化动作及目标，B 为每轴偏置，W 为每步的动作轴数 × 目标数矩阵。没有有效连接时选择原始 A，连偏置也跳过。阶段头读取关节状态、原始预测、预测步序号、动作块首中末三步和目标。通用模块不计算 TCP 接触点或剩余行程。

[搬盒配置](../config/placement_template.json)通过每个阶段的 `routes` 指定动作轴及允许使用的目标列表。省略 routes 表示该阶段完全旁路。配置中 `carry` 的 x 使用松爪绝对坐标 X，`push` 的 y 使用推送总距离 D。阶段头从当前步连续预测为同一阶段、各步置信度达到 confidence，并且该预测步之后还有 lookahead 步符合条件，才允许修正。lookahead 使用本次输出的未来预测，无需等待后续摄像帧。训练使用专家阶段，验证和回放使用预测阶段。每次训练将配置写入检查点，编辑 JSON 不会改变已训练模型。

[搬盒适配器](placement_template.py)提供 D455 标记特征、目标列顺序和动作轴顺序。训练缓存中的 X、Y、Z 是松爪位置，D 为推送行程，单位均为米。现有适配器要求与缓存相同的 8 个阶段名，可重新排序。目标交换辅助损失仅有 X→x 和 D→y 两条示范进度曲线。新增任务需要提供相应观测特征、标签、动作定义和数据适配，通用网络可以复用。测试中另用了 3 目标、3 阶段、2 轴的配置检查多目标映射。

复现实验需要已有的冻结 ACT 与示范缓存。如需重新生成，用上一节的 phase_data.py 命令，将缓存所在实验目录传给 --source。使用新目录保存训练结果。

```bash
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/../../pyAgxArm:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr:$HOME/.cache/box_transfer/diffusion_policy"
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)_template_act_v2"
"$PY" -u training/train_template_act.py --run "$RUN" --template config/placement_template.json --head-steps 500 --steps 6000
"$PY" -u training/replay_template_act.py --run "$RUN"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_template_act.py
```

用 `placement_inference_worker.load_model("act-relative", checkpoint)` 加载，传入 Path 类型的检查点。默认启用模板规定的全部连接，`model(q, images, enabled_goals=["X"])` 只保留 X，传空列表直接调用原始 ACT。`model.outputs(q, images)` 返回标准化动作、标准化目标、阶段 logits 和含 raw、phase、confidence、mask 的字典。mask 的尺寸为批量 × 50 × 7。此版本不用于双模型切换。详见本次离线报告（`output/placement_policies/20261214_template_act_v2/README.md`）。

## V3 撤手分支对照

保留 V2 的目标和阶段预测以及搬运、推盒动作修正。模板中每个阶段可以省略连接以直接返回原始动作，可以用 `routes` 共享修正网络，也可以用 `residual` 为该阶段分配独立修正网络。二者互斥。[V3-A](../config/placement_v3a.json) 在 clear 中指定 `"residual": {"y": []}`，只学习 Y 偏置。[V3-B](../config/placement_v3b.json) 指定 `"residual": {"y": ["D"]}`，学习 Y 偏置与标准化 D 的增益。推理时 `enabled_goals=[]` 关闭所有修正，包括自主残差。只指定部分目标会保留自主残差。新模型没有改变 V2 配置和默认入口。

复现实验需要 V2 的 act/best.pt、recordings、原始示范缓存和两段验证录像，使用上一节的 Python 环境与 PYTHONPATH。选择新的输出目录，避免覆盖已有实验。

```bash
V3="output/placement_policies/$(date +%Y%m%d_%H%M%S)_template_act_v3"
"$PY" -u training/train_withdrawal.py --run "$V3"
"$PY" -u training/evaluate_withdrawal.py --run "$V3"
"$PY" -u training/replay_withdrawal.py --run "$V3"
```

训练脚本固定 V2，只对 45 条训练示范中的撤手片段训练独立分支。每个配置默认用 42、43、44 三个种子，仅保存首个种子的最终权重。集成评估重现另外两个种子的分支，录像回放使用保存的权重。V2 的目标交换辅助损失只适用于搬运 X 和推盒 D，不能用推盒进度标注撤手。详见验证报告（`output/placement_policies/20261214_template_act_v3/README.md`）。

## V4 阶段转移离线实验

[阶段转移网络](phase_transition.py)读取原 V3-B 当拍关节状态、标准化目标、ACT 动作块第 1、25、50 步及原阶段头在这三步的概率，合计 54 维。单向 GRU 从当前及过去观测预测整个 50 步动作块的八类阶段。每条轨迹独立建立滑动窗口，左侧不足时复制首帧。各窗口的输入只包含截至当拍的观测与预测。固定 V3-B 的所有参数、修正条件、置信度、前瞻步数及控制器集成方式，重新按 GRU 的阶段和置信度选择对应残差。实验不修改在线推理入口。

使用前述训练环境、V3-B 权重及回放数据，以下命令会训练四种窗口，每种 3 个随机种子。已有报告中单帧和 31 帧放在主目录，补测的 8 帧和 16 帧在 short 子目录。复现时可用 --windows 指定子集。保存的 pt 文件中 history 开头的是阶段头，需配合协议中指定散列值的 V3-B 使用，upper 和 lower 为离线观测缓存。

```bash
V4="output/placement_policies/$(date +%Y%m%d_%H%M%S)_transition_v4"
"$PY" -u training/train_phase_transition.py --run "$V4"
"$PY" -u training/cache_phase_recordings.py --run "$V4"
"$PY" -u training/evaluate_phase_transition.py --run "$V4"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_phase_transition.py
```

离线结果与限制（`output/placement_policies/20261214_transition_v4/README.md`）

## V5 单帧阶段分类复用 ACT 视觉特征

[视觉阶段头](visual_phase.py)在冻结 ACT 的 input_proj 前读取 ResNet18 输出。每次调用仅临时注册读取钩子，返回或发生异常时移除。ACT 对两路图像按 camera_names 顺序各编码一次，仍使用原精度的特征图。阶段分支选取所需视角，每个视角为 512 × 4 × 5，以 FP16 保存，恢复为 FP32 后按空间位置投影为 16 通道，再合并空间网格和相机，得到 64 维视觉特征。动作分支、目标分支和残差网络使用 V3-B 的冻结参数。每拍预测 50 步阶段，保留原置信度和连续阶段限制，不使用历史窗口。

训练脚本把相机名称和是否使用 ACT 动作写入 config.visual_phase。A 使用全局特征和关节状态，B 额外使用原始 ACT 的第 1、25、50 步动作，C 在 B 上再加入腕部特征。另设仅使用关节状态和相同动作的单帧对照。V5-A/B/C 的 final.pt 可直接用 placement_inference_worker.load_model("act-relative", path) 加载。enabled_goals=[] 直接调用冻结 ACT，其他模板保留原有接口。权重仅做离线评估，未设为默认。

使用前述训练环境、V3-B 权重、阶段缓存、五十条 HDF5 示范和两段历史录像，复现时新建目录。

```bash
V5="output/placement_policies/$(date +%Y%m%d_%H%M%S)_visual_phase_v5"
"$PY" -u training/cache_visual_phase.py --run "$V5"
"$PY" -u training/train_visual_phase.py --run "$V5"
"$PY" -u training/evaluate_visual_phase.py --run "$V5"
"$PY" -u training/check_visual_phase.py --run "$V5"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_visual_phase.py
```

实验结果和局限（`output/placement_policies/20261214_visual_phase_v5/README.md`）

## V6 推盒和撤手复用 D455 特征修正动作

[模板配置](../config/placement_visual_action.json)通过 camera、phases、axis、goal 指定已有修正路径。[视觉动作头](visual_action.py)复用 ACT 编码的全局相机特征图，投影为 32 维，与关节状态、标准化 D 和 V5-B 的 50 步 Y 动作一起输入推盒 push 和撤手 clear 各自的网络。两者共用视觉投影。只在原阶段和动作掩码允许的步上叠加 Y 残差。其他轴保持 V5-B 输出，关闭 D 时跳过新增修正，enabled_goals=[] 时直接调用原 ACT。

本实验固定使用 20261214_visual_phase_v5 的 V5-B/final.pt 和 cache、V2 示范缓存、V3-B 两段录像状态。沿用前述训练环境和 PYTHONPATH，使用新目录运行。

```bash
V6="output/placement_policies/$(date +%Y%m%d_%H%M%S)_visual_action_v6"
"$PY" -u training/train_visual_action.py --run "$V6"
"$PY" -u training/evaluate_visual_action.py --run "$V6"
"$PY" -u training/check_visual_action.py --run "$V6"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_visual_action.py
```

训练脚本保存首个种子的完整 final.pt 和各次实验的动作头。评估脚本比较 V5-B、零图像对照、完整模型、单分支和图像错位实验。检查脚本通过 act-relative 推理入口加载完整权重。默认实机配置保持不变。详见离线验证报告（`output/placement_policies/20261214_visual_action_v6/README.md`）。

## V7 推盒转撤手时的时间集成对照

本实验固定 V6 的模型输出、阶段标签和修正条件，只对 Y 的时间集成做离线重算。使用现有 V6 的 protocol.json、D455 动作头、示范与录像结果，以及 V6 所需的父模型和数据缓存。默认路径指向 20261214_visual_action_v6，可用 --source 修改。使用前述训练环境和 PYTHONPATH，输出到新目录。

```bash
V7="output/placement_policies/$(date +%Y%m%d_%H%M%S)_ensemble_reset_v7"
"$PY" -u training/evaluate_ensemble_reset.py --run "$V7"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_ensemble_reset.py
```

[集成实现](ensemble_reset.py) · [评估脚本](evaluate_ensemble_reset.py) · 实验报告和曲线（`output/placement_policies/20261214_ensemble_reset_v7/README.md`）

## V8 推盒和撤手共用连续 Y 修正

[连续修正配置](../config/placement_continuous_y.json)使用 continuous 开关把 push 与 clear 归为一组。仅在当前预测属于组内时，从动作块首步到第一次离开组之前，共用一个残差网络直接修正原始 ACT 的 Y。原有 X 路径、阶段预测和目标预测保持冻结。A 将新分支的视觉输入置零，B 直接输入全局相机特征。两者的完整配置分别保存在权重中。关闭 D 将旁路 Y，关闭所有目标时保留原 ACT。

沿用 V6 的训练环境和数据缓存，评估还会读取 20261214_visual_action_v6 的三个 D455 动作头及对照结果。使用新目录运行以下命令。

```bash
V8="output/placement_policies/$(date +%Y%m%d_%H%M%S)_continuous_y_v8"
"$PY" -u training/train_continuous_y.py --run "$V8"
"$PY" -u training/evaluate_continuous_y.py --run "$V8"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_continuous_y.py
```

实验报告及曲线（`output/placement_policies/20261214_continuous_y_v8/README.md`） · [模型](visual_action.py) · [训练](train_continuous_y.py) · [验证](evaluate_continuous_y.py)

## V9 比较目标框坐标进入编码器与解码器的效果

[GoalAttentionACT](goal_attention.py)读取原版相对 TCP ACT。控制组仅微调，A 在编码器输入末尾追加目标向量，B 将同一个目标向量加到 50 个解码器查询上。两种方案使用实际目标框中心，保留 D455 的绿框。离线调用 train_placement.predict 时，A 和 B 需要在批次提供 goal_uv，形状为批量 × 2，数值为原图中心除以原图宽和高。权重中保存训练集统计量。[实机验证入口](../docs/placement_validation.md)检测到权重含 goal_uv_mean 时，会把当拍绘制在 D455 上的原图框坐标传给推理进程，由进程按训练时的方式计算 goal_uv。

使用前述训练环境和 PYTHONPATH。依赖原版相对 TCP ACT、20261211_1412 的 audit.json、20261214_phase_goal_act 和 20261214_visual_phase_v5 的缓存、V3-B 的历史状态及四段录像。新建实验目录后按顺序运行。

```bash
V9="output/placement_policies/$(date +%Y%m%d_%H%M%S)_goal_attention_v9"
"$PY" -u training/train_goal_attention.py --run "$V9"
"$PY" -u training/cache_goal_attention.py --run "$V9"
"$PY" -u training/evaluate_goal_attention.py --run "$V9"
"$PY" -u training/check_goal_attention.py --run "$V9"
OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_goal_attention.py
```

默认种子为 42、43、44，三组各训练 1200 步。每组保存首个种子的完整 final.pt。delta 文件保存各个种子训练过的参数值，需覆盖到原版权重上，不能直接相加。实验结果与局限（`output/placement_policies/20261214_goal_attention_v9/README.md`）

### V10-A 松爪 X 和推送终点 Y 监督

沿用上一节 Python 环境、训练数据和缓存。评估需要 V9 的 A 组、换框缓存、bias_audit/live.csv 和四份 V9-A 实机轨迹。下列命令只进行训练与离线回放。默认运行 train_goal_attention.py 仍训练原有 V9 三组。

```bash
V9="output/placement_policies/20261214_goal_attention_v9"
V10="output/placement_policies/$(date +%Y%m%d_%H%M%S)_endpoint_v10"
"$PY" -u training/train_goal_attention.py --run "$V10" --endpoints
"$PY" -u training/evaluate_endpoints.py --base "$V9" --run "$V10"
"$PY" -u training/replay_endpoints.py --base "$V9" --run "$V10"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_endpoint_loss.py test/test_goal_attention.py
```

[损失实现](endpoint_loss.py) · 评估和回放结果（`output/placement_policies/20261215_endpoint_v10/README.md`）

## 多阶段任务学习 V1：FSM+ACT

这一系列单独编号。首版保持相对 TCP 原版的双相机、图上绿框、网络尺寸和 50 步动作块，三个 ACT 分别初始化、独立归一化、训练及选权。训练集为 45 条，整条留出 1、18、27、35、45。每阶段 4,000 步，批量 16。松爪与撤手由状态机单独管理。

| 策略 | 纳入的阶段 | 结束事件 | 训练 / 验证起点 |
|---|---|---|---:|
| carry | P5 搬到松爪位 | open | 22,708 / 2,490 |
| reposition | 从 retreat_open 起，包含收爪、转正、调开度、接近和初触 | push | 24,368 / 2,706 |
| push | 接触后推送 | clear | 8,941 / 906 |

[训练脚本](train_multistage.py)先核对原版模型摘要、审计文件、阶段顺序及试次划分。若下一阶段首帧为 b，则末个有效观测为 b−2，其标签来自 b−1。按阶段切片后再生成相对动作，越界部分不计入归一化及损失。每份权重的 stage_spec 保存阶段名、边界事件与切分清单摘要。

在本项目目录使用原有 CUDA 环境。训练需要 50 条原始示范、已审计的 HDF5、原始相对 TCP 权重及 action_matrix/checkpoints.json。反馈回放使用未画框的 D455 原始视频，换框测试另用 [历史红绿盒录像](replay_placement_matrix.py)。下面会创建新的输出目录。

```bash
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/..:$PWD/../../pyAgxArm:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr:$HOME/.cache/box_transfer/diffusion_policy"
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)_multistage_v1"
"$PY" -u training/train_multistage.py --output "$RUN" --steps 4000 --batch-size 16
"$PY" -u training/evaluate_multistage.py --run "$RUN"
"$PY" -u training/check_multistage.py --run "$RUN"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_multistage.py
```

[状态机](multistage_fsm.py)依次识别搬运、张爪、调姿、推送、撤手和结束。仅从训练示范拟合目标框中心到松爪 X 与推送终点 Y 的映射，用于反馈判定。三个 ACT 的网络输入均不含额外数值坐标。[离线评估](evaluate_multistage.py)分别报告按专家分段的动作误差、按实测反馈切换的时间和交接跳变。切换后各模型单独做时间集成。只在已有观测上比较目标指令，不向机械臂下发动作。单模型真机入口拒绝单阶段权重。

本次训练报告（`output/placement_policies/20261215_multistage_v1/README.md`） · 分段记录（`output/placement_policies/20261215_multistage_v1/segments.json`） · [换框检查](check_multistage.py)

## 多阶段任务学习 V2：FSM+ACT

V2 的第一次交接发生在夹爪张开并退出盒子之后。第二次交接发生在调姿接近盒面之后。三个模型沿用 V1 的网络规模、同一批 45 条训练示范和 5 条验证示范。训练切片按 30 Hz 观测索引计数。

| 模型 | 第一条标签 | 最后一段动作 | 训练 / 验证起点 |
|---|---|---|---:|
| ACT-1 | P5 搬运 | 松爪后张爪退出 | 30,359 / 3,340 |
| ACT-2 | 第一条收爪命令 | 调姿并靠近盒面 | 17,024 / 1,889 |
| ACT-3 | 推盒 | 撤手，至等待盒子停稳前 | 13,038 / 1,361 |

训练脚本对齐 `stages.csv` 的 close 和 HDF5 的第一个收爪动作。后者已经是下一控制间隔的标签，两段在这个索引直接相接。ACT-1 每批 1/8 的起点取第一条松爪命令，另 1/8 在其前 32 拍到后 4 拍内抽取。ACT-3 每批 1/4 的起点取示范开始撤手前 12 拍到后 4 拍。两者分别对推理时前八步的夹爪或 Y 加权监督，越界标签不参与损失。

ACT-3 另做[推送进度对照](train_push_progress.py)。用训练集拟合 D455 目标框中心到推送终点 Y 的映射。每拍给模型增加两个连续输入，即剩余 Y 距离与相对历史最远点的回撤距离，按 5 mm 缩放后取反双曲正弦。只用当拍及历史反馈计算。输出仍是 50 步相对 TCP 动作。训练图像对照组和进度组后，以下命令选用进度组评估。运行前沿用上一节的 PY 和 PYTHONPATH。

```bash
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)_multistage_v2_retreat"
"$PY" -u training/train_multistage.py --version 2 --output "$RUN"
"$PY" -u training/train_push_progress.py --run "$RUN" --steps 3000
"$PY" -u training/evaluate_multistage_v2.py --run "$RUN" --progress
"$PY" -u training/check_multistage.py --run "$RUN"
```

这轮调整切分时，图像对照组的推送和撤手片段已经单独训练，因此第一条训练命令另传了 `--reuse-push output/placement_policies/20261215_multistage_v2`。逐条核对训练划分、推盒窗口、权重元数据与回读记录，再复制权重。上面的复现命令从头训练三段。V1 保持原入口。

本轮报告（`output/placement_policies/20261215_multistage_v2_retreat/README.md`） · 反馈回放（`output/placement_policies/20261215_multistage_v2_retreat/feedback.json`） · 原始分数与事件（`output/placement_policies/20261215_multistage_v2_retreat/results.json`）

### 单独检查网络输出

在上述环境运行 `"$PY" training/inspect_native_act.py --run "$RUN"`。使用验证示范的分段边界和真实观测，绕开现场 FSM、路径判断及各段控制逻辑，分别比较网络当前步和原生时间平均。70 mm 与 35 mm 只用于统计开度越过中点的时刻。时刻按各自片段从零开始计数。

在 5 条留出示范上，ACT-1 第一次开度预测达到 70 mm 比示范提前 14～38 拍，原生时间平均提前 2～17 拍。ACT-2 交接首拍原始开度为 −3.47～−2.62 mm，实际设备不能执行负开度。示范进入撤手时，ACT-3 的当前步有 4 条仍向前，第 50 步的 Y 位移在 5 条上均已为负值。该检查使用示范观测，不能给出模型独立闭环成功率。

分段指标（`output/placement_policies/20261215_multistage_v2_retreat/native_metrics.json`） · 6,590 拍原始预测（`output/placement_policies/20261215_multistage_v2_retreat/native_predictions.csv`）

## 离线状态发现实验（Tanwani 2021 HSMM 与 Motion2Vec）

在同一批 50 条完整放盒示范上，研究不指定阶段次序、边界或时长时学出的隐状态。整条留出 1、18、27、35、45，按原时间轴采样至 10 Hz。参考 [Tanwani 等，IJRR 2021](https://calinon.ch/papers/Tanwani-IJRR2021.pdf) 第 3、5、6 节。此次只做离线分段，沿用项目双相机，视觉骨干改为冻结的 ImageNet ResNet-18。

从本项目目录运行。需要原始 stages.csv、20261211_1412 的 audit.json 和 episodes，以及本机训练环境中的 PyTorch、torchvision、h5py、SciPy、scikit-learn、Numba 和 Matplotlib。第一步使用 torchvision 的 resnet18-f37072fd.pth。

```bash
PY="$HOME/miniforge3/envs/umi_blackwell/bin/python"
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/../../pyAgxArm"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="output/placement_policies/$(date +%Y%m%d_%H%M%S)_state_discovery"
"$PY" training/discovery_data.py --run "$RUN"
"$PY" -u training/discover_states.py --run "$RUN"
"$PY" training/evaluate_discovery.py --run "$RUN"
"$PY" training/plot_discovery.py --run "$RUN"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_state_discovery.py
```

[观测缓存](discovery_data.py)只读取时间、实测关节和夹爪、双相机 RGB。全局图保留导出数据已有的目标绿框。[训练脚本](discover_states.py)默认运行 7 组，K 取 4、8、12、16，种子为 42、43、44。只跑无阶段标签组可给训练脚本传 `--methods motion tcp pca svtcn pseudo`，其中 pseudo 依赖同目录 svtcn 的训练集路径。补跑 `--methods m2v m2v_t` 后可执行完整评估和绘图。每组每个种子的目录独立，新运行使用新目录。

- motion 使用关节角、开度与一阶变化率。tcp 使用基座系线速度、角速度、开度及开度变化率。两者都用实测反馈和离线平滑。
- pca 直接压缩视觉特征。svtcn 以同轨迹相隔 1–6 帧为正例、7–12 帧为负例。pseudo 用同 K、同种子的 svtcn 训练集 HSMM 状态构造三元组，叠加时间对比损失，重训一轮。
- m2v 和 m2v_t 用训练集事件标签构造跨帧三元组，后者也用时间对比损失。所有投影头输出 32 维单位向量，平方距离间隔 0.2，Adam 训练 1000 步，每种损失每步 128 个三元组。视觉分支在 HSMM 前降至 8 维。标准化和 PCA 仅在训练集拟合。

[序列模型](discovery_hsmm.py)在各轨迹独立起止的条件下用 K-means 初始化全协方差高斯，HMM 的初始和转移概率从均匀分布开始，采用缩放前向后向 EM，协方差加 0.01 I，概率计数加 0.001。最多 50 轮，每帧对数似然变化小于 0.0001 时提前停止。按训练 HMM Viterbi 连续段估计时长均值与标准差，去掉段间自转移并重新归一化。显式时长在正整数上离散归一化，标准差下限一帧，上限时长为最长训练轨迹的两倍。整轨 HSMM Viterbi 解码不强制左右顺序，允许返回旧状态。每个方法与种子的 model_K.npz 保存标准化空间的参数，时长单位为 10 Hz 帧，paths_K.npz 保存两种解码路径。pseudo 的特征变换和投影按 K 分目录。

[评估](evaluate_discovery.py)使用 11 个原始记录阶段，从 carry 到 wait_for_box_to_settle，跳过采集前的 P5_settled。边界按 ±0.5 秒一对一匹配。ARI 使用全部留出帧，无须给状态命名。指标表中的事件列是五条留出示范的命中数，汇总表对种子求均值。实验报告与时间轴（`output/placement_policies/20261215_state_discovery/README.md`）

## 自动估计隐状态数量（HDP-HSMM）

[采样器](hdp_hsmm.py)参考 [Johnson 和 Willsky，JMLR 2013](https://jmlr.org/papers/v14/johnson13a.html) 的有限弱极限近似。在上一节缓存基础上，使用关节、末端速度和两组视觉投影。[训练](auto_states.py)只读取观测和视觉特征变换，不读固定 K 模型或事件记录。m2v 投影在上一轮使用过训练标签。仅做无阶段标签实验时，可给训练命令加 `--methods motion tcp svtcn`。

沿用上节的 PY、PYTHONPATH 和单线程环境变量。默认最多两个 CPU 工作进程，使用 `--workers 1` 可以串行运行。下列两次训练按顺序运行。默认数据源为上一轮的 20261215_state_discovery，另有缓存时可指定 `--source`。

```bash
AUTO="output/placement_policies/$(date +%Y%m%d_%H%M%S)_auto_states"
"$PY" training/auto_states.py --run "$AUTO"
"$PY" training/evaluate_auto_states.py --run "$AUTO"
"$PY" training/auto_states.py --run "$AUTO/at10hz" --stride 1 --methods motion tcp --limits 32
"$PY" training/evaluate_auto_states.py --run "$AUTO/at10hz"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q test/test_auto_states.py test/test_state_discovery.py
```

每个方法、种子与容量上限的目录内，trace.csv 为采样记录，draw.npz 为训练集代表样本及其路径，initial 和 log_a 保存对数概率，rate 对应持续帧数减一的泊松均值。paths.npz 按示范编号保存 Viterbi 路径。[评估脚本](evaluate_auto_states.py)独立读取留出事件，输出状态统计、分段和指标。实验结果与数量变化图（`output/placement_policies/20261215_auto_states/README.md`）
